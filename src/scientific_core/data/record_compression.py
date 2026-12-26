"""Cooperative resumable compression of confirmed, immutable recording segments."""
from concurrent.futures import CancelledError
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from threading import Event
from time import monotonic

from ..platform_storage import replace, sync_directory, sync_file
from ..resources import Resources, ResourceBusy, StorageQuotaExceeded
from ..runtime.diagnostics import _phase, _counters
from .record_log import RecordingCorrupt, RecordingIOError, _invalid
from .record_segments import (LAYOUT_BYTES, SCRATCH, _Checkpoint, _Scan, _ENTRY, _FRAME, _RAW,
                              _compress, _io_error, _read, _read_footer)


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Physical file lengths include index, layout and original checkpoint."""
    segment: int
    before: int
    after: int
    converted_packets: int

    @property
    def saved_bytes(self):
        return self.before-self.after


@dataclass(frozen=True, slots=True)
class CompressionStatus:
    enabled: bool
    paused: bool
    running: bool
    pending_segments: int
    repacked_segments: int
    skipped_segments: int
    reclaimed_bytes: int
    waiting: str | None
    segment: int | None = None
    phase: str | None = None
    total_packets: int = 0
    prepared_packets: int = 0
    verified_packets: int = 0
    staged_bytes: int = 0
    slices: int = 0
    resumptions: int = 0
    reused_packets: int = 0
    concurrent_slices: int = 0


@dataclass(frozen=True, slots=True)
class _Plan:
    number: int
    prior: _Checkpoint
    end: _Checkpoint
    resources: Resources
    concurrent: bool
    registered: int
    growth: int


def _write(stream, data):
    if stream.write(data) != len(data):
        raise OSError("Short compression write.")


def _check_file(path, summary, original, index):
    # Re-read the on-disk index too. A previously cached good index cannot
    # authorize replacing a file that has since been damaged.
    actual, footer = _read_footer(path)
    if actual != summary or footer != original or sha256(index).digest() != summary.index_hash:
        _invalid()
    with path.open("rb") as stream:
        stream.seek(summary.size)
        if _read(stream, len(index)) != index:
            _invalid()


class _Resume:
    """Only indexes and scan cursors persist in memory between admitted slices."""
    def __init__(self, plan, existing):
        self.number = plan.number
        self.total = plan.end.count
        self.source = _Scan(plan.prior)
        self.index = bytearray()
        self.offset = self.added = self.reused = 0
        self.existing = existing
        self.verify = None
        self.summary = None
        self.identity = None
        self.source_identity = None

    @property
    def phase(self):
        if self.summary is not None:
            return "publish"
        if self.verify is not None:
            return "verify"
        return "recover" if self.offset < self.existing else "encode"

    def reuse(self, log, stream, row, codec, length):
        # A previous process may have stopped halfway through a frame. Never
        # trust its length or its digest alone. Compare with verified input.
        if self.offset >= self.existing:
            return None
        try:
            saved, code, size = log._frame(stream, self.existing-self.offset)
            if (saved != row or size > length or codec != _RAW and code != codec):
                _invalid()
        except RecordingCorrupt:
            stream.seek(self.offset)
            stream.truncate()
            self.existing = self.offset
            return None
        self.reused += 1
        return code

    def convert(self, log, source, target, row, codec, length):
        first, stop, _, raw, digest = row
        code = self.reuse(log, target, row, codec, length)
        if code is None:
            if codec == _RAW:
                code, data = _compress(raw, log._itemsize) if len(raw) >= 16 else (_RAW, raw)
            else:
                source.seek(-length, 1)
                code, data = codec, _read(source, length)
            _write(target, _FRAME.pack(first, stop, code, len(data), digest))
            _write(target, data)
        self.added += codec == _RAW and code != _RAW
        self.index.extend(_ENTRY.pack(first, stop, self.offset, code))
        self.offset = target.tell()


def _prepare(log, plan, work, check, step):
    end = plan.end
    source = log._path(plan.number)
    scan = work.source
    mode = "r+b" if log._resume_size else "x+b"
    with log._packing.open(mode) as target:
        target.seek(work.offset)
        try:
            with source.open("rb") as stream:
                stream.seek(scan.offset)
                while scan.offset < end.size:
                    step()
                    work.convert(log, stream, target, *scan.read(log, stream, end.size))
            if scan.summary() != end:
                _invalid()
            _check_file(source, end, end.pack(), scan.index)
            check()
            if work.offset+LAYOUT_BYTES >= end.size:
                return False
            _write(target, work.index)
            _write(target, end.layout(work.offset, work.added, sha256(work.index).digest()))
            target.truncate()
            work.verify = _Scan(plan.prior)
            scan.index.clear()
        finally:
            # A cooperative stop is always between complete packets. A torn
            # write after a hard process exit is handled by reuse() instead.
            sync_file(target)
    return True


def _verify_copy(log, plan, work, step):
    path = log._packing
    summary, footer = _read_footer(path)
    original = plan.end.pack()
    if footer != original:
        _invalid()
    scan = work.verify
    with path.open("rb") as stream:
        stream.seek(scan.offset)
        while scan.offset < summary.size:
            step()
            scan.read(log, stream, summary.size)
    if scan.summary() != summary.physical():
        _invalid()
    _check_file(path, summary, original, scan.index)
    work.summary = summary


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _install(log, plan, summary, check):
    # All handles, including the verifier's, are closed before replacing on Windows.
    # A busy reader/producer wins. Never wait here while holding a disk reservation.
    if not log._lock.acquire(blocking=False):
        raise ResourceBusy("writer")
    try:
        log._open()
        check()
        if log._sealed[plan.number] is not plan.end:
            raise ResourceBusy("changed")
        try:
            replace(log._packing, log._path(plan.number))
            sync_directory(log._root)
            log._sealed[plan.number] = summary
            log._sealed_bytes -= plan.end.length-summary.length
            log._reduction += summary.reduction
            log._added += summary.added
            log._repacked += 1
            if log._cache[0] == plan.number:
                log._cache = (-1, None)
        except BaseException as exc:
            # The replacement may already be visible. The unchanged recording
            # head validates both representations on the next open.
            log._uncertain = True
            raise RecordingIOError("reopen_required") from exc
    finally:
        log._lock.release()


def _rewrite(owner, plan, check, step):
    log = owner.log
    n, before = plan.number, plan.end.length
    initial = log._resume_size
    # Retained bytes were already charged by the previous slice. Reserve
    # only the possible increase, without using the producer's headroom.
    admission = log._claim.budget._rewrite(plan.growth) if log._claim else nullcontext()
    with admission as change:
        installed = keep = False
        try:
            if owner.work is None:
                owner.work = _Resume(plan, initial)
            work = owner.work
            if work.number != n:
                _invalid()
            source_identity = _identity(log._path(n))
            if work.source_identity is None:
                work.source_identity = source_identity
            elif work.source_identity != source_identity:
                _invalid()
            if work.identity is not None and _identity(log._packing) != work.identity:
                _invalid()
            check()
            if work.verify is None and not _prepare(log, plan, work, check, step):
                return CompressionResult(n, before, before, 0)
            if work.summary is None:
                _verify_copy(log, plan, work, step)
            _install(log, plan, work.summary, check)
            installed = True
        except ResourceBusy as busy:
            keep = True
            return busy.resource
        except (CancelledError, OSError):
            # On an interrupted write the next task rebuilds its cursors
            # from the verified prefix only. Never publish this copy as is.
            keep = True
            raise
        finally:
            if keep and log._packing.exists() and log._packing.stat().st_size:
                if not initial:
                    sync_directory(log._root)
                identity = _identity(log._packing)
                if owner.work is not None:
                    owner.work.identity = identity
                log._resume_number, log._resume_size = n, identity[2]
            else:
                log._packing.unlink(missing_ok=True)
                log._resume_number, log._resume_size = None, 0
            if change is not None:
                change.growth = log._resume_size-initial
                if installed:
                    change.growth += work.summary.length-before
        if (metrics := _counters()) is not None:
            metrics.written_bytes += work.summary.length
            metrics.written_blocks += work.summary.added
        return CompressionResult(n, before, work.summary.length, work.summary.added)


class _Compression:
    """Owner chooses the candidate. A single worker owns staging until collection."""

    def __init__(self, log, group, producer, largest, packets):
        self.log = log
        log._adaptive = True
        self.group = group
        self.producer = producer
        self.scratch = 6*largest + SCRATCH
        self.packets = packets
        self.retained = None if log._claim else group.reserve(Resources(disk_bytes=log._resume_size))
        self.work = None
        self.slices = self.resumptions = self.reused = self.concurrent = 0
        self.paused = False
        self.interrupt = Event()
        self.cursor, self.skipped = log._resume_number or 0, 0
        self.until = 0
        self.reason = None
        self._advance()

    def _advance(self):
        while self.cursor < len(self.log._sealed):
            n = self.cursor
            end = self.log._sealed[n]
            prior = self.log._sealed[n-1] if n else _Checkpoint()
            if not end.reduction and end.packets-prior.packets > end.compressed-prior.compressed:
                break
            self.cursor += 1
        self.log._lane.advanced(self.cursor)

    def status(self, load):
        work = self.work
        verify = work.verify if work else None
        phase = work.phase if work else ("recover" if self.log._resume_size else None)
        return CompressionStatus(True, self.paused or "compress" in load.paused,
                "compress" in load.active, max(0,len(self.log._sealed)-self.cursor),
                self.log._repacked, self.skipped,
                self.log._reduction-self.log._repacked*LAYOUT_BYTES, load.waiting.get("compress"),
                work.number if work else self.log._resume_number, phase,
                work.total if work else 0, len(work.index)//_ENTRY.size if work else 0,
                len(verify.index)//_ENTRY.size if verify else 0, self.log._resume_size,
                self.slices, self.resumptions, self.reused+(work.reused if work else 0),
                self.concurrent)

    def plan(self, concurrent):
        log = self.log
        if not log._lock.acquire(blocking=False):
            return "writer"
        try:
            log._open()
            self._advance()
            if self.cursor < len(log._sealed):
                n = self.cursor
                end = log._sealed[n]
                prior = log._sealed[n-1] if n else _Checkpoint()
                if end.stop > log.state.archived:
                    return "archive"
                if self.paused:
                    return "paused"
                if monotonic() < self.until:
                    return self.reason
                # With a persistent budget the worker charges the staging peak
                # there. Otherwise require a UARM temporary disk grant.
                # Verification and replacement do not grow the file. A full
                # volume must not prevent an already staged copy freeing space.
                complete = self.work is not None and self.work.verify is not None
                growth = 0 if complete else end.length-log._resume_size
                disk = 0 if log._claim else growth
                return _Plan(n, prior, end, Resources(1, self.scratch, disk, 2),
                             concurrent, log.state.registered, growth)
            return None
        finally:
            log._lock.release()

    def defer(self, reason):
        self.reason = reason
        # A writer collision is usually only a single head replacement.
        # poll() checks the lock again before submitting any work. A long
        # cooldown here would waste every gap between successive packets.
        if reason in ("writer", "ingress", "preempted", "recording_io"):
            self.until = 0
        else:
            self.until = monotonic() + (0.5 if reason == "storage_bytes" else 0.05)

    def complete(self, result):
        self.cursor = result.segment+1
        self.log._lane.advanced(self.cursor)
        self.skipped += int(result.saved_bytes == 0)
        self.reused += self.work.reused
        self.work = None
        self.until = 0

    def discard(self):
        """Only the scheduler owner may discard a stopped, unpublished copy."""
        log = self.log
        with log._access():
            size = log._resume_size
            if size:
                admission = log._claim.budget._rewrite(0) if log._claim else nullcontext()
                with admission as change:
                    log._packing.unlink(missing_ok=True)
                    log._resume_number, log._resume_size = None, 0
                    if change is not None:
                        change.growth = -size
                    if self.retained is not None:
                        self.retained.resize(Resources())
                    self.work = None
                    sync_directory(log._root)
            return size

    def execute(self, ctx, plan):
        log = self.log
        # A time target may be exceeded by one indivisible packet or sync.
        maximum = min(self.packets, 4) if plan.concurrent else self.packets
        deadline = monotonic() + (0.008 if plan.concurrent else 0.05)
        processed = 0

        def check():
            ctx.checkpoint()
            if log._lane.yield_io():
                raise ResourceBusy("recording_io")
            if self.interrupt.is_set():
                raise ResourceBusy("preempted")
            if not plan.concurrent and (self.producer.locked() or log.state.registered != plan.registered):
                raise ResourceBusy("ingress")
            host = self.group._host
            if pressure := self.group.pressure:
                raise ResourceBusy(pressure)
            with host._lock:
                if host._interactions:
                    raise ResourceBusy("interaction")

        def step():
            nonlocal processed
            check()
            if processed >= maximum or processed and monotonic() >= deadline:
                raise ResourceBusy("slice")
            processed += 1

        try:
            with _phase("recording_compress"), log._lane.compress():
                check()
                self.slices += 1
                self.resumptions += int(bool(log._resume_size))
                self.concurrent += int(plan.concurrent)
                return _rewrite(self, plan, check, step)
        except StorageQuotaExceeded:
            return "storage_bytes"
        except ResourceBusy as busy:
            return busy.resource
        except RecordingIOError:
            raise
        except OSError as exc:
            raise _io_error(exc) from exc
