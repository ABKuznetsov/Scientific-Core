"""Immutable method checkpoints. Only the journal can make a blob discoverable."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from os import utime
from pathlib import Path
import re

from ..persistence.storage import write_atomic
from ..resources import PreparedKey, ResourceBusy, StorageQuotaExceeded
from ..revisions import Snapshot
from ..transport import DataRef


class _Unavailable(Exception):
    """Only absence or damage of optional bytes permits a cold start."""


@dataclass(frozen=True, slots=True)
class _PreparedState:
    snapshot: Snapshot

    def __len__(self):
        return len(self.snapshot.payload)


def _key(source):
    ref = source.state_ref
    return PreparedKey(ref.fingerprint.sha256, str(ref.size), "method-state", "1",
                       source.schema.type_id, str(source.schema.version), "bytes", source.scope)


def _read(path, ref, schema):
    with path.open("rb") as stream:
        if stream.seek(0, 2) != ref.size:
            raise ValueError("Wrong method state length.")
        stream.seek(0)
        snapshot = Snapshot(schema, stream.read(ref.size))
        if len(snapshot.payload) != ref.size or stream.read(1) or snapshot.fingerprint != ref.fingerprint:
            raise ValueError("Corrupt method state.")
        return snapshot


class StateStore:
    """One local writer. The two private directories must never overlap the journal."""
    def __init__(self, group, directory, memory_bytes, disk_bytes):
        if type(disk_bytes) is not int or disk_bytes < 0 or (disk_bytes and directory is None):
            raise ValueError("Expected a nonnegative local disk allowance and a state directory.")
        self.group = group
        self.memory = group.prepared_cache(memory_bytes, authorize=lambda _: False)
        self.root = None if directory is None else Path(directory).resolve()
        self.limit = disk_bytes
        self.ram = self.disk = self.durable = self.bypasses = self.invalid = self.writes = 0
        self.evictions = 0
        if self.root is not None:
            if group.storage_budget is None:
                raise ValueError("Durable method state requires a persistent storage budget.")
            group.storage_budget._check_root(self.root)
            self.objects = self.root / "states"
            self.local = self.root / "disposable"
            for path in (self.objects, self.local):
                if path.is_symlink():
                    raise ValueError("Expected private method state directories.")
                path.mkdir(parents=True, exist_ok=True)
            self._trim(self.limit)
            if self.limit:
                with group.storage_budget._lock:
                    group.storage_budget._disposable.add(self)

    def _entries(self):
        if self.root is None:
            return []
        return [p for p in self.local.iterdir() if re.fullmatch("sc-state-[0-9a-f]{64}", p.name)
                and p.is_file() and not p.is_symlink()]

    def _trim(self, limit):
        entries = self._entries()
        total = sum(p.stat().st_size for p in entries)
        if total > limit:
            for path in sorted(entries, key=lambda p: p.stat().st_mtime_ns):
                total -= path.stat().st_size
                path.unlink()
                self.evictions += 1
                if total <= limit:
                    break
        return total

    def clear(self):
        capacity = self.memory.cache_bytes
        self.memory.resize(0)
        self.memory.resize(capacity)
        self._trim(0)

    def remember(self, source, snapshot):
        self.memory._remember_idle(_key(source), _PreparedState(snapshot))

    def save(self, snapshot):
        ref = DataRef(snapshot.fingerprint, len(snapshot.payload))
        path = self.objects / ref.fingerprint.sha256
        # A previous save of these bytes may already belong to an accepted run.
        if path.exists():
            with path.open("rb") as stream:
                if stream.seek(0, 2) == ref.size:
                    stream.seek(0)
                    if file_digest(stream, "sha256").hexdigest() == ref.fingerprint.sha256:
                        return ref
        self._write(path, snapshot.payload, True)
        self.writes += 1
        return ref

    def _write(self, path, data, durable):
        with self.group.storage_budget._reserve(path.parent, len(data), disposable=not durable):
            write_atomic(path, data, sync_directory=durable)

    def _load(self, ref, schema):
        digest = ref.fingerprint.sha256
        path = self.local / ("sc-state-" + digest)
        if self.limit and ref.size <= self.limit:
            try:
                data = _read(path, ref, schema)
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                self.invalid += 1
            else:
                self.disk += 1
                try:
                    utime(path)
                except OSError:
                    pass
                return data
        try:
            data = _read(self.objects / digest, ref, schema)
        except (FileNotFoundError, ValueError) as error:
            raise _Unavailable from error
        self.durable += 1
        if ref.size <= self.limit and self.group.pressure is None:
            try:
                self._trim(self.limit - ref.size)
                self._write(path, data.payload, False)
            except (OSError, StorageQuotaExceeded):
                self.bypasses += 1
        return data

    @contextmanager
    def acquire(self, source, check):
        ref = source.state_ref
        if self.root is None or ref.size > self.group.limits.memory_bytes:
            self.bypasses += 1
            yield None
            return
        key = _key(source)
        loaded = False
        def prepare():
            nonlocal loaded
            loaded = True
            return _PreparedState(self._load(ref, source.schema))

        def allowed(_):
            check()
            return True

        # Acquire on the owner. Never retain the reservation while waiting for worker capacity.
        with ExitStack() as stack:
            try:
                data = stack.enter_context(self.memory._acquire(key, ref.size, prepare, allowed,
                                                              payload_type=_PreparedState))
            except ResourceBusy:
                self.bypasses += 1
                yield None
                return
            except _Unavailable:
                self.invalid += 1
                yield None
                return
            if not loaded:
                self.ram += 1
            yield data.snapshot
