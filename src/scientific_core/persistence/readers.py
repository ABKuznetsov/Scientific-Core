"""Shared metadata leases for independent descriptors of a portable file."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import os
from threading import Condition, Lock
from types import MappingProxyType

from ..lifecycle import ScopeClosed
from ..transport.disk import _checkpoint
from ..transport.memory import _allocation, _hold_payload
from .catalog_io import _MAGIC, _MAX_INDEX, _PREFIX, check_limit
from .journal import JournalInvalid, JournalPositionConflict


def stamp(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def check_header(stream, index, budget=None):
    stream.seek(0)
    length = index.start - _PREFIX.size
    if stream.read(_PREFIX.size) != _PREFIX.pack(_MAGIC, length, bytes.fromhex(index.file_id)):
        raise JournalInvalid("Project header changed.")
    digest = sha256()
    task = _allocation.get()
    window = min(length, 65536, task.available if task else 65536)
    if budget is not None and (task is None or task.budget is not budget):
        window = min(window, budget.usage().available)
    if not window:
        raise MemoryError("Insufficient memory for a project header.")
    with _hold_payload(budget, window):
        while length:
            _checkpoint()
            data = stream.read(min(length, window))
            if not data:
                raise JournalInvalid("Truncated project header.")
            digest.update(data)
            length -= len(data)
            del data
    if digest.hexdigest() != index.file_id:
        raise JournalInvalid("Project index changed.")


@dataclass(slots=True)
class Entry:
    index: object
    key: tuple
    size: int = 0
    users: int = 0
    history: object = None
    history_bytes: int = 0
    lock: Lock = field(default_factory=Lock)


class _IdleTables:
    """Whole verified indexes, oldest first. All transitions use the host memory lock."""

    def __init__(self, group):
        self._cache = OrderedDict()
        self._cached_size = self.evictions = 0
        group._register_cache(self)

    def put(self, entry):
        self._cache[entry.key] = entry
        self._cached_size += entry.history_bytes

    def take(self, entry):
        if self._cache.pop(entry.key, None) is None:
            return 0
        self._cached_size -= entry.history_bytes
        return entry.history_bytes

    def _evict_oldest(self):
        _, entry = self._cache.popitem(last=False)
        size = entry.history_bytes
        entry.history = None
        entry.history_bytes = 0
        self._cached_size -= size
        self.evictions += 1
        return size

    def trim(self, limit):
        before = self._cached_size
        while self._cached_size > limit:
            self._evict_oldest()
        return before - self._cached_size

    def close(self):
        self.trim(0)


class ProjectReaders:
    """One explicit trust scope. Only active readers keep a generation alive."""

    def __init__(self, group, max_bytes):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Expected a nonnegative shared index limit.")
        self._group = group
        self._limit = max_bytes
        self._condition = Condition(group._host._lock)
        self._idle = _IdleTables(group)
        self._entries = {}
        self._building = set()
        self._readers = set()
        self._pinned = self._hits = self._loads = self._opening = 0
        self._closed = False

    def open(self, path, *, expected_id=None, catalog_limit=None):
        """Recheck each descriptor's header, even on a hit."""
        from .project_file import ProjectFile
        with self._condition:
            self._check()
            self._opening += 1
        try:
            return ProjectFile(path, expected_id=expected_id, memory_budget=self._group._host.memory,
                               catalog_limit=catalog_limit, _pool=self)
        finally:
            with self._condition:
                self._opening -= 1
                self._condition.notify_all()

    def stats(self):
        with self._condition:
            return dict(readers=len(self._readers), indexes=len(self._entries), hits=self._hits,
                        loads=self._loads, reserved_bytes=self._pinned + self._idle._cached_size,
                        pinned_bytes=self._pinned, cached_bytes=self._idle._cached_size,
                        max_bytes=self._limit,
                        history_bytes=sum(e.history_bytes for e in self._entries.values()),
                        histories=sum(e.history is not None for e in self._entries.values()),
                        evictions=self._idle.evictions, closed=self._closed)

    def _check(self):
        if self._closed or self._group._stopped:
            raise ScopeClosed("Project reader group closed.")

    def trim_history(self):
        """Release unused history pages. Windows in progress and file indexes stay pinned."""
        with self._condition:
            self._check()
            return self._idle.trim(0)

    @contextmanager
    def _lease_history(self, entry):
        # The reader holds entry.lock throughout. Eviction only sees idle entries
        # and never takes that lock. Never hold the memory lock over a file read.
        with self._condition:
            self._check()
            size = self._idle.take(entry)
            if size:
                self._charge(size)
        try:
            yield
        finally:
            with self._condition:
                if entry.history_bytes:
                    self._charge(-entry.history_bytes)
                    if self._closed or self._group._stopped or self._group.pressure == "memory":
                        entry.history = None
                        entry.history_bytes = 0
                    else:
                        self._idle.put(entry)

    def _charge(self, delta):
        with self._condition:
            if delta > 0:
                self._check()
                available = min(self._limit - self._pinned, self._group._host._capacity(self._group._path))
                if delta > available:
                    raise MemoryError("Shared project index exceeds available memory.")
                self._idle.trim(self._limit - self._pinned - delta)
            self._group._results(delta)
            self._pinned += delta

    def _join(self, reader, expected_id, limit):
        from .project_file import _PackedStore, _read_index
        stream = reader._stream
        key = stamp(stream)
        prefix = stream.read(_PREFIX.size)
        if len(prefix) != _PREFIX.size:
            raise JournalInvalid("Incomplete project header.")
        magic, length, digest = _PREFIX.unpack(prefix)
        if magic != _MAGIC or length > _MAX_INDEX:
            raise JournalInvalid("Unsupported project header.")
        check_limit(limit, length + _PREFIX.size)
        if expected_id is not None and digest.hex() != expected_id:
            raise JournalPositionConflict("Unexpected project file identity.")
        key += (digest,)
        while True:
            with self._condition:
                self._check()
                if key not in self._building:
                    entry = self._entries.get(key)
                    if entry is None:
                        self._building.add(key)
                    else:
                        entry.users += 1
                    break
                self._condition.wait(.05)
            _checkpoint()
        # Never hold a ledger or pool lock across a file read.
        if entry is not None:
            try:
                check_header(stream, entry.index, self._group._host.memory)
                self._attach(reader, entry, hit=True)
            except BaseException:
                self._leave(reader, entry)
                raise
            return entry
        reserved = 0
        try:
            # Fixed admission units, not an estimate of the interpreter's RSS.
            size = 1024 + 4 * (length + _PREFIX.size)
            self._charge(size)
            reserved = size
            stream.seek(0)
            store = _PackedStore(None, None)
            index = _read_index(stream, store, length + _PREFIX.size)
            if index.file_id != digest.hex():
                raise JournalInvalid("Project index changed during load.")
            reader._offsets(index, store)
            store.offsets = MappingProxyType(store.offsets)
            index.resolver._manifests = MappingProxyType(index.resolver._manifests)
            index.catalog._sources = MappingProxyType(index.catalog._sources)
            index.catalog._locations = MappingProxyType(index.catalog._locations)
            entry = Entry(index, key, size, 1)
            self._attach(reader, entry, hit=False)
            reserved = 0
            return entry
        finally:
            with self._condition:
                if reserved:
                    self._charge(-reserved)
                self._building.remove(key)
                self._condition.notify_all()

    def _attach(self, reader, entry, *, hit):
        _checkpoint()
        if stamp(reader._stream) != entry.key[:-1]:
            raise JournalInvalid("Project file changed while opening.")
        with self._condition:
            self._check()
            self._readers.add(reader)
            if hit:
                self._hits += 1
            else:
                self._entries[entry.key] = entry
                self._loads += 1

    def _leave(self, reader, entry):
        with self._condition:
            self._readers.discard(reader)
            entry.users -= 1
            if not entry.users:
                del self._entries[entry.key]
                self._idle.take(entry)
                self._charge(-entry.size)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._opening)
            readers = tuple(self._readers)
        for reader in readers:
            reader.close()
