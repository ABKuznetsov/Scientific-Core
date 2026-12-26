"""Bounded block delivery. One host serializes readers and project updates."""
from base64 import urlsafe_b64encode
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from tempfile import TemporaryFile

from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..project import ProjectChange
from ..runtime.diagnostics import _phase, _counters
from ..transport import DataRef
from ..transport.disk import TemporaryDiskBudget, TemporaryDiskQuotaExceeded
from ..transport.memory import MemoryBudget, _hold_payload
from .arrays import _checkpoint


class StreamConflict(ValueError):
    """A stream key was reused with a different block or reader group."""


class StreamGap(ValueError):
    """A required interval [expected, received) is missing."""

    def __init__(self, expected, received):
        self.expected, self.received = expected, received
        super().__init__(f"Missing stream positions [{expected}, {received}).")


@dataclass(frozen=True, slots=True)
class StreamBlock:
    position: int
    payload: bytes
    metadata: bytes
    reference: DataRef | None


@dataclass(frozen=True, slots=True)
class StreamUsage:
    blocks: int
    memory_bytes: int
    peak_bytes: int
    disk_bytes: int
    spilled: int
    blocked: int


@dataclass(slots=True)
class _Entry:
    digest: str
    size: int
    content: object
    release: ExitStack


def _token(digest):
    return urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _key(*parts, size):
    return _token(sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:size])


def _digest(payload, metadata, reference):
    result = sha256(len(metadata).to_bytes(8, "big"))
    result.update(metadata)
    if reference is None:
        result.update(b"-")
    else:
        result.update(f"{reference.size}:{reference.fingerprint.sha256}:".encode())
    result.update(payload)
    return _token(result.digest())


def _position(n):
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError("Expected a nonnegative 63-bit position.")


class BlockStream:
    """Bounded fan-out with independent live cursors and one common commit point."""

    def __init__(self, app, project_id, stream_id, readers, *, max_blocks, max_bytes,
                 journal=None, memory_budget=None, disk_budget=None):
        _check_identifier(stream_id, "Stream ID")
        app.store.current(project_id)
        if type(readers) is not tuple or not readers or len(set(readers)) != len(readers):
            raise ValueError("Expected distinct required readers.")
        for reader in readers:
            _check_identifier(reader, "Reader ID")
        if type(max_blocks) is not int or max_blocks < 1 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Invalid buffer limits.")
        if memory_budget is not None and not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Expected MemoryBudget.")
        if disk_budget is not None and not isinstance(disk_budget, TemporaryDiskBudget):
            raise TypeError("Expected TemporaryDiskBudget.")
        self._project = project_id
        self._journal = journal
        self._limit = max_blocks
        self._cap = max_bytes
        self._memory, self._disk = memory_budget, disk_budget
        self._bytes = self._peak = self._disk_bytes = self._spilled = self._blocked = 0
        self._spill_workspace = 0
        self._closed = False
        self._entries = {}
        self._head = self._next = 0
        # The command receipt survives both checkpoint codecs and journal compaction.
        self._prefix = "stream1:" + _key(project_id, stream_id, size=24) + ":"
        self._group = _key(*sorted(readers), size=16)
        self._cursor = 0
        self._history = {}
        if journal is not None:
            from ..persistence.journal import SessionJournal
            if type(journal) is not SessionJournal or journal.app is not app:
                raise ValueError("Journal must belong to this session.")
            self._recover()
        self._positions = dict.fromkeys(readers, self._head)

    def _recover(self):
        session = self._journal.app.commands
        for event in session.events():
            self._cursor += 1
            if not event.command_id.startswith(self._prefix):
                continue
            suffix = event.command_id[len(self._prefix):]
            match = re.fullmatch(r"([\w-]{22}):([0-9a-f]{1,16}):([\w-]{43})", suffix)
            if (not match or match[1] != self._group or match[2] != format(self._head, "x")
                    or event.before.project_id != self._project
                    or session.accepted_change(event.command_id) is None):
                raise StreamConflict("Invalid stream receipt or changed required readers.")
            self._history[self._head] = match[3]
            self._head += 1
        self._next = self._head

    @property
    def committed(self):
        """First position not covered by a shared commit."""
        return self._head

    def usage(self):
        return StreamUsage(len(self._entries), self._bytes, self._peak,
                           self._disk_bytes, self._spilled, self._blocked)

    def _check(self):
        if self._closed:
            raise ScopeClosed("Stream is closed.")
        _checkpoint()

    def position(self, reader):
        self._check()
        return self._positions[reader]

    def offer(self, position, payload, *, metadata=b"", reference=None):
        """Nonblocking admission. Retry the same position after backpressure."""
        self._check()
        _position(position)
        if type(payload) is not bytes or type(metadata) is not bytes:
            raise TypeError("Blocks and metadata require immutable bytes.")
        if reference is not None and type(reference) is not DataRef:
            raise TypeError("Expected DataRef.")
        if position > self._next:
            raise StreamGap(self._next, position)
        with _phase("stream_offer"):
            digest = _digest(payload, metadata, reference)
            if position < self._next:
                pending = self._entries.get(position)
                stored = pending.digest if pending else self._history.get(position)
                if stored != digest:
                    raise StreamConflict("Different or expired block at this position.")
                return "pending" if pending else "committed"
            try:
                if len(self._entries) >= self._limit:
                    raise BlockingIOError("Block limit reached.")
                self._put(StreamBlock(position, payload, metadata, reference), digest)
            except (BlockingIOError, TemporaryDiskQuotaExceeded) as error:
                self._blocked += 1
                if isinstance(error, TemporaryDiskQuotaExceeded):
                    raise BlockingIOError("Spill budget exhausted.") from error
                raise
            self._next += 1
            return "accepted"

    def _put(self, block, digest):
        size = len(block.payload) + len(block.metadata)
        if self._memory is not None and size > self._memory.limit:
            raise MemoryError("A single block exceeds the read budget.")
        if size > self._cap and (self._disk is None or size > self._disk.limit):
            raise MemoryError("A single block cannot fit in memory or spill storage.")
        with ExitStack() as stack:
            # Keep room to read older spills before accepting younger RAM entries.
            # The high-water mark resets when the disk backlog drains.
            capacity = self._cap
            if self._memory is not None:
                capacity = min(capacity, self._memory.limit - self._spill_workspace)
            if self._bytes + size <= capacity and (
                    self._memory is None or self._memory._try_acquire(size)):
                if self._memory is not None:
                    stack.callback(self._memory._release, size)
                content = block
                self._bytes += size
                self._peak = max(self._bytes, self._peak)
            else:
                if self._disk is None:
                    raise BlockingIOError("Stream memory limit reached.")
                stack.enter_context(self._disk._reserve(size))
                file = stack.enter_context(TemporaryFile(dir=self._disk.directory, buffering=0))
                for data in (block.metadata, block.payload):
                    if file.write(data) != len(data):
                        raise OSError("Incomplete temporary stream write.")
                content = (file, len(block.metadata), block.reference)
                self._disk_bytes += size
                self._spill_workspace = max(self._spill_workspace, size)
                self._spilled += 1
                if (metrics := _counters()) is not None:
                    metrics.written_bytes += size
            self._entries[block.position] = _Entry(digest, size, content, stack.pop_all())

    def _get(self, position):
        if position == self._next:
            return None
        entry = self._entries[position]
        if isinstance(entry.content, StreamBlock):
            return entry.content
        file, offset, reference = entry.content
        with _hold_payload(self._memory, entry.size):
            file.seek(0)
            metadata = file.read(offset)
            payload = file.read(entry.size - offset)
            if _digest(payload, metadata, reference) != entry.digest:
                raise ValueError("Temporary stream block is corrupt.")
            return StreamBlock(position, payload, metadata, reference)

    def read(self, reader):
        """Return the next required block without moving the reader."""
        return self._get(self.position(reader))

    def latest(self):
        """Preview only. This never changes a required cursor."""
        self._check()
        return self._get(self._next - 1) if self._entries else None

    def advance(self, reader, position):
        """Record completed work in memory. Publication is a separate host decision."""
        _position(position)
        if self.position(reader) != position or position not in self._entries:
            raise StreamConflict("Reader does not own this pending position.")
        self._positions[reader] += 1

    def commit(self, position, change=None, *, tasks=None):
        self._check()
        _position(position)
        if position != self._head or position not in self._entries:
            raise StreamConflict("Commit must cover the oldest pending block.")
        if min(self._positions.values()) <= position:
            raise BlockingIOError("Waiting for required readers.")
        with _phase("stream_commit"):
            state = None
            if self._journal is not None:
                if type(change) is not ProjectChange or change.expected.project_id != self._project:
                    raise ValueError("Supply a change for the bound project.")
                session = self._journal.app.commands
                if any(e.command_id.startswith(self._prefix) for e in session.events(self._cursor)):
                    raise StreamConflict("Another consumer committed this stream. Reconnect.")
                digest = self._entries[position].digest
                name = f"{self._prefix}{self._group}:{position:x}:{digest}"
                state = self._journal.apply(name, change, tasks=tasks)
                self._history[position] = digest
                self._cursor = len(session._events)
            elif change is not None or tasks is not None:
                raise ValueError("Durable publication requires a journal.")
            self._head += 1
            self._release(position)
            return state

    def _release(self, position):
        entry = self._entries.pop(position)
        if isinstance(entry.content, StreamBlock):
            self._bytes -= entry.size
        else:
            self._disk_bytes -= entry.size
            if not self._disk_bytes:
                self._spill_workspace = 0
        entry.release.close()

    def close(self):
        self._closed = True
        self._history.clear()
        self._journal = None
        with ExitStack() as stack:
            for position in self._entries:
                stack.callback(self._release, position)
