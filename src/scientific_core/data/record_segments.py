"""Append-only numeric segments with a single atomic head and indexed checkpoints."""
from bisect import bisect_right
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace as evolve
import errno
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct
from threading import RLock
import zlib

from ..platform_storage import file_lock, replace, sync_directory, sync_file
from ..resources import ResourceBusy, StorageQuotaExceeded
from ..runtime.diagnostics import _phase, _counters
from ..transport.chunks import _inflate
from .record_log import (_Registration, _State, RecordingCorrupt, RecordingIOError, StreamLoss,
                         _extend, _invalid, _json)
from .series import _check
from .streams import StreamConflict


# A segment is frames, then a packed search index and a fixed-size cumulative
# checkpoint. Only HEAD decides which bytes have committed, even during rotation.
_FRAME = Struct(">QQBQ32s")  # first, stop, codec, encoded length, logical digest
_ENTRY = Struct(">QQQB")     # first, stop, frame offset, codec
_FOOTER = Struct(">9Q32s32s")
# Optional physical layout before the original, chain-bound footer. The
# original footer stays identical even when an early segment is repacked.
_LAYOUT = Struct(">QQ32s")
LAYOUT_BYTES = _LAYOUT.size + 32
_MAX_ENTRIES = 4096
_RAW, _ZLIB, _LOSS, _SHUFFLED = range(4)
HEAD = "recording.head"
DEFAULT_SEGMENT = 64 << 20
# Active index, cached index, sealing and verification buffers and zlib workspace.
SCRATCH = 5 * _MAX_ENTRIES * _ENTRY.size + (384 << 10)
RESUME_SCRATCH = 2 * _MAX_ENTRIES * _ENTRY.size


@dataclass(frozen=True, slots=True)
class RecordingStorage:
    """File lengths include indexes and the head. Logical bytes include break masks."""
    version: int
    segment_bytes: int | None
    segments: int
    sealed: int
    checkpoint: int
    logical_bytes: int
    encoded_bytes: int
    compressed_packets: int
    file_bytes: int
    reserved_bytes: int
    recovery: str
    checked_on_open: int
    repacked_segments: int = 0
    reclaimed_bytes: int = 0
    staged_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    stop: int = 0
    size: int = 0
    count: int = 0
    stored: int = 0
    packets: int = 0
    losses: int = 0
    lost: int = 0
    encoded: int = 0
    compressed: int = 0
    chain: bytes = b""
    index_hash: bytes = b""
    reduction: int = 0
    added: int = 0

    @property
    def length(self):
        return (self.size + self.count*_ENTRY.size + _FOOTER.size
                + (LAYOUT_BYTES if self.reduction else 0))

    def physical(self):
        """Summary expected when scanning this representation with the original prior."""
        if not self.reduction:
            return self
        return evolve(self, encoded=self.encoded-self.reduction, compressed=self.compressed+self.added,
                      reduction=0, added=0)

    def pack(self):
        return _FOOTER.pack(self.stop, self.size, self.count, self.stored, self.packets, self.losses,
                            self.lost, self.encoded, self.compressed, self.chain, self.index_hash)

    def layout(self, size, added, index_hash):
        info = _LAYOUT.pack(size, added, index_hash)
        footer = self.pack()
        return info + sha256(info+footer).digest() + footer


class _Scan:
    """Incremental verification of one physical extent, independent of file handles."""
    def __init__(self, prior):
        self.index = bytearray()
        self.offset = 0
        self.stop, self.stored, self.chain = prior.stop, prior.stored, prior.chain.hex()
        self.packets, self.losses, self.lost = prior.packets, prior.losses, prior.lost
        self.encoded, self.compressed = prior.encoded, prior.compressed

    def read(self, log, stream, size):
        if len(self.index) >= _MAX_ENTRIES*_ENTRY.size:
            _invalid()
        row, codec, length = log._frame(stream, size-self.offset)
        first, end, reason, raw, digest = row
        if first != self.stop:
            _invalid()
        self.index.extend(_ENTRY.pack(first, end, self.offset, codec))
        if reason is None:
            self.packets += 1
            self.stored += len(raw)
            self.encoded += length
            self.compressed += codec in (_ZLIB, _SHUFFLED)
        else:
            self.losses += 1
            self.lost += end-first
        self.chain = _extend(self.chain, digest)
        self.stop = end
        self.offset += _FRAME.size + length
        if (metrics := _counters()) is not None:
            metrics.proofs += 1
            metrics.stored_bytes += length
            metrics.decoded_bytes += len(raw)
        return row, codec, length

    def summary(self):
        return _Checkpoint(self.stop, self.offset, len(self.index)//_ENTRY.size, self.stored,
                           self.packets, self.losses, self.lost, self.encoded, self.compressed,
                           bytes.fromhex(self.chain), sha256(self.index).digest())


def _read_footer(path):
    if path.is_symlink() or not path.is_file():
        _invalid()
    with path.open("rb") as stream:
        length = stream.seek(0, 2)
        if length < _FOOTER.size:
            _invalid()
        stream.seek(-_FOOTER.size, 2)
        footer = _read(stream, _FOOTER.size)
        end = _Checkpoint(*_FOOTER.unpack(footer))
        if length != end.length:
            if length > end.length or length < _FOOTER.size+LAYOUT_BYTES:
                _invalid()
            stream.seek(-_FOOTER.size-LAYOUT_BYTES, 2)
            info = _read(stream, _LAYOUT.size)
            if _read(stream, 32) != sha256(info+footer).digest():
                _invalid()
            size, added, digest = _LAYOUT.unpack(info)
            if not 0 < added <= end.count or size+LAYOUT_BYTES >= end.size:
                _invalid()
            end = evolve(end, size=size, index_hash=digest, reduction=end.size-size, added=added)
            if end.length != length:
                _invalid()
    return end, footer


def _read(stream, n):
    raw = stream.read(n)
    if len(raw) != n:
        _invalid()
    return raw


def _io_error(exc):
    if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return RecordingIOError("disk_full")
    return RecordingIOError("storage_error")


def _shuffle(raw, width):
    """Group corresponding bytes of native words. The trailing mask round-trips too."""
    return b"".join(raw[j::width] for j in range(width))


def _unshuffle(raw, width):
    data = bytearray(len(raw))
    offset = 0
    for j in range(width):
        length = (len(raw)-j+width-1)//width
        data[j::width] = raw[offset:offset+length]
        offset += length
    return bytes(data)


def _compress(raw, width):
    # Probe bounded, word-aligned slices before spending CPU on a large packet.
    # Small integers and close floating-point values often share upper bytes.
    codec = _ZLIB
    if len(raw) >= 16384:
        step = len(raw)//(4*width)*width
        sample = b"".join(raw[j*step:j*step+512] for j in range(4))
        plain = len(zlib.compress(sample, 1))
        shuffled = len(zlib.compress(_shuffle(sample, width), 1))
        if min(plain, shuffled) >= len(sample):
            return _RAW, raw
        if shuffled*10 < plain*9:
            codec = _SHUFFLED
    candidate = zlib.compress(_shuffle(raw, width) if codec == _SHUFFLED else raw, 1)
    return (codec, candidate) if len(candidate) < len(raw) else (_RAW, raw)


def _encode(row, compression, width):
    first, stop, reason, raw, digest = row
    if reason is not None:
        codec, data = _LOSS, reason.encode("ascii")
    else:
        codec, data = _RAW, raw
        if compression != "raw" and len(raw) >= 16:
            codec, data = _compress(raw, width)
    return codec, _FRAME.pack(first, stop, codec, len(data), digest), data


class _Segments(_Registration):
    def __init__(self, directory, profile, *, create, limit, width, batch, segment_bytes,
                 compression, recovery, budget, reserve_bytes, lane):
        self._lane = lane
        self._profile = dict(profile, version=2)
        self._itemsize = 4 if profile["format"] in ("f","i") else 8
        self._external = profile["sink"] is not None
        self._width, self._batch, self.limit = width, batch, limit
        self._target = segment_bytes
        self._compression, self._recovery = compression, recovery
        self._lock = RLock()
        self._closed = self._uncertain = False
        self._sealed = []
        self._cache = (-1, None)
        self._tail = bytearray()
        self._size = self._encoded = self._compressed = self._checked = 0
        self._head_size = self._sealed_bytes = 0
        self._reduction = self._added = self._repacked = 0
        self._tip = bytes(32)
        self.state = _State()
        root = self._root = Path(directory).resolve()
        self._head = root / HEAD
        self._stage = root / ".recording.next"
        self._packing = root / ".recording.resume"
        self._resume_size = 0
        self._resume_number = None
        self._claim = None
        if budget is not None:
            budget._check_root(root)
        if create:
            root.mkdir(parents=True, exist_ok=True)
        elif not self._head.is_file():
            raise FileNotFoundError(self._head)
        with ExitStack() as held, _phase("recording_open"):
            try:
                held.enter_context(file_lock(root / ".recording.lock"))
            except BlockingIOError as exc:
                raise ResourceBusy("recording_writer") from exc
            if create and any(p.name != ".recording.lock" for p in root.iterdir()):
                raise FileExistsError("Use an empty recording directory.")
            if not create:
                self._restore_head()
            if budget is not None:
                self._claim = budget._claim(root, reserve_bytes)
                held.callback(self._claim.close)
            if create:
                self._target = segment_bytes or DEFAULT_SEGMENT
                sync_directory(root.parent)
                self._publish(self.state)
            held.callback(self._release_buffers)
            self._held = held.pop_all()

    def _release_buffers(self):
        self._sealed.clear()
        self._tail.clear()
        self._cache = (-1, None)

    def _path(self, number):
        return self._root / f"part-{number:016x}.scs"

    @contextmanager
    def _access(self):
        with self._lock:
            self._open()
            try:
                yield self.state
            except RecordingIOError:
                raise
            except OSError as exc:
                raise _io_error(exc) from exc

    def storage(self):
        with self._access() as state:
            return RecordingStorage(2, self._target, len(self._sealed)+bool(self._size),
                    len(self._sealed), self._sealed[-1].stop if self._sealed else 0,
                    state.stored, self._encoded-self._reduction, self._compressed+self._added,
                    self._head_size+self._sealed_bytes+self._size,
                    self._claim.remaining if self._claim else 0, self._recovery, self._checked,
                    self._repacked, self._reduction-self._repacked*LAYOUT_BYTES, self._resume_size)

    def checkpoint(self):
        with self._access() as state, _phase("recording_checkpoint"):
            if self._size:
                self._publish(state, seal=True)
            return state.registered

    def _same_segment(self, row, tail):
        # A persistent storage claim can have an exact per-packet peak.
        # Keep that path single. Use the raw size as a pre-encoding bound.
        if self._claim:
            return
        size = self._size + _FRAME.size + len(row[3])
        entries = len(self._tail) // _ENTRY.size + 1
        for item in tail:
            if size >= self._target or entries >= _MAX_ENTRIES:
                break
            yield item
            size += _FRAME.size + len(item[3])
            entries += 1

    def _store(self, state, row=None, *, seal=False, following=()):
        # Compute the exact admission (old + staged HEAD, including any footer)
        # before touching a file. The index remains private until replacement.
        number = len(self._sealed)
        size, packed, compressed = self._size, self._encoded, self._compressed
        parts, entry = [], b""
        for frame in ((row, *following) if row is not None else ()):
            codec, header, data = _encode(frame, self._compression, self._itemsize)
            entry += _ENTRY.pack(frame[0], frame[1], size, codec)
            parts.extend((header, data))
            size += len(header)+len(data)
            packed += len(data) if codec != _LOSS else 0
            compressed += codec in (_ZLIB, _SHUFFLED)
            seal = size >= self._target or len(self._tail)+len(entry) >= _MAX_ENTRIES*_ENTRY.size
        tip = self._tip
        if seal:
            index = self._tail + entry
            footer = _FOOTER.pack(state.registered, size, len(index)//_ENTRY.size, state.stored,
                                  state.packets, state.losses, state.lost, packed, compressed,
                                  bytes.fromhex(state.chain), sha256(index).digest())
            parts.extend((index, footer))
            checkpoint = _Checkpoint(*_FOOTER.unpack(footer))
            tip = sha256(tip + footer).digest()
        raw = _json(dict(profile=self._profile, state=asdict(state), segment_bytes=self._target,
                         sealed=number+int(seal), tip=tip.hex(), tail=0 if seal else size))
        head = sha256(raw).digest() + raw
        peak = sum(map(len, parts)) + len(head)
        admission = self._claim.admit(peak, peak-self._head_size) if self._claim else nullcontext()
        with admission:
            self._commit(number, parts, head)
            try:
                if seal:
                    self._sealed.append(checkpoint)
                    self._sealed_bytes += checkpoint.length
                    self._tail.clear()
                    self._tip = tip
                elif entry:
                    self._tail.extend(entry)
                self._size = 0 if seal else size
                self._encoded, self._compressed = packed, compressed
                self._head_size, self.state = len(head), state
            except BaseException:
                self._uncertain = True
                raise
        if row and (metrics := _counters()) is not None:
            metrics.packed_bytes += sum(len(parts[2*i+1]) for i in range(1+len(following)))

    def _commit(self, number, parts, head):
        path = self._path(number)
        publishing = appended = staged = False
        try:
            if parts:
                with path.open("r+b" if self._size else "xb") as stream:
                    if stream.seek(0, 2) != self._size:
                        _invalid()
                    appended = True
                    with _phase("recording_segment_write"):
                        for part in parts:
                            if stream.write(part) != len(part):
                                raise OSError("Short segment write.")
                    with _phase("recording_segment_sync"):
                        sync_file(stream)
                if not self._size:
                    sync_directory(self._root)
            with self._stage.open("xb") as out:
                staged = True
                if out.write(head) != len(head):
                    raise OSError("Short head write.")
                with _phase("recording_head_sync"):
                    sync_file(out)
            publishing = True
            with _phase("recording_head_publish"):
                replace(self._stage, self._head)
                sync_directory(self._root)
        except BaseException as exc:
            # Beyond this point a replacement could already be visible. Never
            # truncate a possibly committed frame. Reopening resolves the tail.
            self._uncertain = publishing
            if not publishing:
                try:
                    if staged:
                        self._stage.unlink()
                    if appended:
                        self._discard_suffix(path, self._size)
                except OSError:
                    self._uncertain = True
            if self._uncertain:
                raise RecordingIOError("reopen_required") from exc
            if isinstance(exc, OSError):
                raise _io_error(exc) from exc
            raise

    def _discard_suffix(self, path, size):
        if size:
            with path.open("r+b") as stream:
                stream.truncate(size)
                sync_file(stream)
        else:
            path.unlink()
        sync_directory(self._root)

    def _frame(self, stream, remaining):
        if remaining < _FRAME.size:
            _invalid()
        first, stop, codec, length, digest = _FRAME.unpack(_read(stream, _FRAME.size))
        if not first < stop < 2**63 or length > remaining-_FRAME.size:
            _invalid()
        n = stop-first
        if codec == _LOSS:
            if not 1 <= length <= 128:
                _invalid()
            try:
                reason = _read(stream, length).decode("ascii")
            except UnicodeDecodeError:
                _invalid()
            data = b""
        else:
            reason = None
            expected = n*self._width+(n+7)//8
            if (n > self._batch or codec not in (_RAW, _ZLIB, _SHUFFLED) or length > expected
                    or codec == _RAW and length != expected):
                _invalid()
            data = _read(stream, length)
            if codec in (_ZLIB, _SHUFFLED):
                try:
                    data = _inflate(data, expected)
                    if codec == _SHUFFLED:
                        data = _unshuffle(data, self._itemsize)
                except ValueError:
                    _invalid()
        row = self._validate((first, stop, reason, data, digest))
        return row, codec, length

    def _scan(self, number, size, prior):
        scan = _Scan(prior)
        with self._path(number).open("rb") as stream:
            while scan.offset < size:
                _check()
                scan.read(self, stream, size)
                self._checked += 1
        return scan.index, scan.summary()

    def _restore_head(self):
        if self._head.is_symlink() or self._stage.is_symlink() or self._packing.is_symlink():
            _invalid()
        self._head_size = self._head.stat().st_size
        if not 32 < self._head_size <= len(_json(self._profile))+8192:
            _invalid()
        data = self._head.read_bytes()
        if sha256(data[32:]).digest() != data[:32]:
            _invalid()
        try:
            head = json.loads(data[32:])
            if _json(head) != data[32:] or set(head) != {
                    "profile", "state", "segment_bytes", "sealed", "tip", "tail"}:
                _invalid()
            state = self._parse_state(_json(head["state"]))
        except (ValueError, TypeError, RecursionError):
            _invalid()
        number, target, size = head["sealed"], head["segment_bytes"], head["tail"]
        if (type(number) is not int or not 0 <= number <= state.packets+state.losses
                or type(target) is not int or not 1 <= target < 2**63
                or type(size) is not int or not 0 <= size < target):
            _invalid()
        if (_json(head["profile"]) != _json(self._profile)
                or self._target is not None and self._target != target):
            raise StreamConflict("Recording identity, layout, segment target or sink changed.")
        self._target = target
        prior = _Checkpoint()
        for i in range(number):
            _check()
            end, footer = _read_footer(self._path(i))
            if (not prior.stop < end.stop <= state.registered
                    or not 1 <= end.count <= _MAX_ENTRIES
                    or end.count != end.packets-prior.packets+end.losses-prior.losses
                    or end.size < end.count*_FRAME.size
                    or end.reduction > end.encoded-prior.encoded
                    or end.compressed-prior.compressed+end.added > end.packets-prior.packets
                    or any(getattr(end,k) < getattr(prior,k) for k in
                           ("stored","packets","losses","lost","encoded","compressed"))):
                _invalid()
            self._tip = sha256(self._tip+footer).digest()
            self._sealed.append(end)
            self._sealed_bytes += end.length
            self._reduction += end.reduction
            self._added += end.added
            self._repacked += int(bool(end.reduction))
            if self._recovery == "full":
                index, checked = self._scan(i, end.size, prior)
                if checked != end.physical() or self._index(i) != index:
                    _invalid()
            prior = end
        if self._tip.hex() != head["tip"]:
            _invalid()
        path = self._path(number)
        if path.is_symlink() or (size and not path.is_file()):
            _invalid()
        actual = path.stat().st_size if path.exists() else 0
        if actual < size:
            _invalid()
        if size:
            self._tail, prior = self._scan(number, size, prior)
        if ((prior.stop, prior.stored, prior.packets, prior.losses, prior.lost, prior.chain.hex()) !=
                (state.registered, state.stored, state.packets, state.losses, state.lost, state.chain)):
            _invalid()
        if state.stored > self.limit:
            raise StorageQuotaExceeded(state.stored, self.limit)
        self._size, self.state = size, state
        self._encoded, self._compressed = prior.encoded, prior.compressed
        if state.losses:
            gaps = self.losses(state.archived, 1)
            if gaps and gaps[0].first < (state.pending or state.archived+1):
                _invalid()
        # A failed/crashed append only affects the active suffix. All published
        # roots and checkpoint extents have been validated before this repair.
        if actual > size or not size and path.exists():
            self._discard_suffix(path, size)
        if self._stage.exists():
            self._stage.unlink()
            sync_directory(self._root)
        # Older writers discarded their temporary .pack on every open.
        legacy = self._root / ".recording.pack"
        if legacy.is_symlink():
            _invalid()
        if legacy.exists():
            self._discard_suffix(legacy, 0)
        if self._packing.exists():
            self._find_resume()

    def _find_resume(self):
        # The first absolute position is only a hint. An admitted worker will
        # authenticate every recovered frame against the original before reuse.
        size = self._packing.stat().st_size
        if size >= _FRAME.size:
            with self._packing.open("rb") as stream:
                first = _FRAME.unpack(_read(stream, _FRAME.size))[0]
            n = self._number(first)
            if n < len(self._sealed):
                prior = self._sealed[n-1] if n else _Checkpoint()
                end = self._sealed[n]
                if (prior.stop == first and not end.reduction and size <= end.length
                        and end.stop <= self.state.archived
                        and end.packets-prior.packets > end.compressed-prior.compressed):
                    self._resume_number, self._resume_size = n, size
                    return
        # No possible candidate. This private file has no delivery authority.
        self._discard_suffix(self._packing, 0)

    def _index(self, n):
        if n == len(self._sealed):
            return self._tail
        if self._cache[0] != n:
            info = self._sealed[n]
            with self._path(n).open("rb") as stream:
                stream.seek(info.size)
                raw = _read(stream, info.count*_ENTRY.size)
            if sha256(raw).digest() != info.index_hash:
                _invalid()
            self._cache = (n, raw)
        return self._cache[1]

    def _number(self, at):
        return bisect_right(self._sealed, at, key=lambda cp:cp.stop)

    def _locate(self, at):
        if at >= self.state.registered:
            raise IndexError("No recorded sample at this position.")
        n = self._number(at)
        index = self._index(n)
        pos = bisect_right(range(len(index)//_ENTRY.size), at,
                           key=lambda j:_ENTRY.unpack_from(index, j*_ENTRY.size)[0])-1
        if pos < 0:
            _invalid()
        entry = _ENTRY.unpack_from(index, pos*_ENTRY.size)
        if not entry[0] <= at < entry[1]:
            _invalid()
        return n, entry

    def _load(self, n, entry):
        first, stop, offset, code = entry
        size = self._size if n == len(self._sealed) else self._sealed[n].size
        with self._path(n).open("rb") as stream:
            stream.seek(offset)
            row, codec, _ = self._frame(stream, size-offset)
        if row[:2] != (first, stop) or code != codec:
            _invalid()
        return row[:4]

    def data(self, at):
        with self._access():
            return self._load(*self._locate(at))

    def next_interval(self, at):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            with self._access():
                n, entry = self._locate(at)
                return entry[1], self._load(n, entry)[2] if entry[3] == _LOSS else None
        finally:
            self._lock.release()

    def _gaps(self, first, stop, reverse=False):
        if not self.state.losses or first >= stop:
            return
        numbers = range(self._number(first), self._number(stop-1)+1)
        for n in reversed(numbers) if reverse else numbers:
            end = self.state if n == len(self._sealed) else self._sealed[n]
            if end.losses == (self._sealed[n-1].losses if n else 0):
                continue
            index = self._index(n)
            offsets = range(0, len(index), _ENTRY.size)
            for offset in reversed(offsets) if reverse else offsets:
                entry = _ENTRY.unpack_from(index, offset)
                if entry[3] == _LOSS and entry[1] > first and entry[0] < stop:
                    yield StreamLoss(*self._load(n, entry)[:3])

    def losses(self, first, limit):
        with self._access() as state:
            result = []
            for gap in self._gaps(first, state.registered):
                result.append(gap)
                if len(result) == limit:
                    break
            return tuple(result)

    def last_loss(self, stop):
        with self._access():
            gap = next(self._gaps(0, stop, True), None)
            return gap.stop if gap else 0

    def _skip_losses(self, at):
        while at < self.state.registered:
            n, entry = self._locate(at)
            if entry[3] != _LOSS:
                break
            at = self._load(n, entry)[1]
        return at
