"""Verified streaming transfer and local content-addressed resolution."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import BinaryIO, ContextManager, Protocol

from ..identity import ContentFingerprint
from .. import platform_storage
from .disk import TemporaryDiskBudget, TemporaryDiskQuotaExceeded, TemporaryDiskUsage, _verified_stream, _task_io, _checkpoint
from .memory import MemoryBudget, _read_workspace


@dataclass(frozen=True, slots=True)
class DataRef:
    fingerprint: ContentFingerprint
    size: int

    def __post_init__(self):
        if type(self.fingerprint) is not ContentFingerprint or self.fingerprint.profile != "raw-bytes-v1":
            raise ValueError("Expected a raw content fingerprint.")
        if type(self.size) is not int or self.size < 0:
            raise ValueError("Invalid byte length.")


class DataResolver(Protocol):
    """Trusted local read profile v1. Missing: FileNotFoundError; mismatch: ValueError."""

    def verify(self, ref: DataRef) -> None:
        """Check size and digest of all bytes available for this reference."""
        ...

    def open(self, ref: DataRef) -> ContextManager[BinaryIO]:
        """Yield a verified, stable binary stream from byte zero; close on exit."""
        ...


def _copy(source, write, *, buffer_size=1024 * 1024, limit=None):
    digest = sha256()
    size = 0
    while True:
        _checkpoint()
        amount = buffer_size if limit is None else min(buffer_size, limit - size + 1)
        chunk = source.read(amount)
        if not chunk:
            break
        if limit is not None and len(chunk) > limit - size:
            raise ValueError("Content exceeds declared logical length.")
        if write is not None:
            write(chunk)
        digest.update(chunk)
        size += len(chunk)
        del chunk
    return DataRef(ContentFingerprint("raw-bytes-v1", digest.hexdigest()), size)


def _copy_verified(resolver, ref, write):
    """Write to private staging only. Built-in resolvers can skip a temporary stream."""
    from .chunks import ChunkResolver, SealedChunkResolver, SealedDiskResolver
    from .memory import _allocation, _hold_payload
    if type(resolver) is FileResolver:
        with resolver.hold(ref):
            resolver._checked_copy(ref, write)
    elif type(resolver) in (ChunkResolver, SealedChunkResolver, SealedDiskResolver):
        resolver._copy_manifest(resolver._manifest(ref), write)
    else:
        with resolver.open(ref) as source:
            size = min(65536, ref.size + 1)
            if (task := _allocation.get()) is not None:
                size = min(size, max(1, task.available))
            with _hold_payload(None, size):
                if _copy(source, write, buffer_size=size, limit=ref.size) != ref:
                    raise ValueError("Corrupt external content.")


class FileResolver:
    def __init__(self, directory, *, disk_budget=None, memory_budget=None):
        if disk_budget is not None and not isinstance(disk_budget, TemporaryDiskBudget):
            raise TypeError("Expected TemporaryDiskBudget.")
        if memory_budget is not None and not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Expected MemoryBudget.")
        self._disk_budget = disk_budget
        self._memory_budget = memory_budget
        self._pins = Counter()
        self._collection_lock = RLock()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def put(self, source, expected: DataRef | None = None):
        return self._put(source, expected, nullcontext)

    def _put(self, source, expected, publish_guard):
        """Only the final replacement needs to serialize with a grant change."""
        with NamedTemporaryFile(dir=self.directory, delete=False) as stage:
            path = Path(stage.name)
        try:
            with path.open("wb") as target:
                ref = _copy(source, target.write, limit=expected.size if expected is not None else None)
                if target.tell() != ref.size:
                    raise OSError("Incomplete staged write.")
            if expected is not None and ref != expected:
                raise ValueError("Transferred content does not match the reference.")
            with publish_guard():
                platform_storage.replace(path, self.directory / ref.fingerprint.sha256)
            return ref
        finally:
            path.unlink(missing_ok=True)

    def _checked_copy(self, ref, write):
        size = min(1024 * 1024, ref.size + 1)
        budget = self._memory_budget
        io = _task_io.get()
        if io is not None:
            if budget is not None and budget is not io.host.memory:
                raise ValueError("Resolver uses a different managed memory budget.")
            budget = io.host.memory
            from .memory import _allocation
            size = min(size, max(1, _allocation.get().available))
        if budget is not None:
            size = min(size, max(1, budget.limit))
        if write is not None:
            reservation = _read_workspace(budget, size, 0)
        else:
            reservation = nullcontext() if budget is None else budget.reserve(size)
        with reservation, (self.directory / ref.fingerprint.sha256).open("rb", buffering=0) as source:
            if _copy(source, write, buffer_size=size, limit=ref.size) != ref:
                raise ValueError("Corrupt content.")

    def verify(self, ref: DataRef):
        with self.hold(ref):
            self._checked_copy(ref, None)

    @contextmanager
    def hold(self, ref: DataRef):
        """Keep a local reference live for collect_unused on this resolver."""
        if type(ref) is not DataRef:
            raise TypeError("Expected DataRef.")
        name = ref.fingerprint.sha256
        with self._collection_lock:
            self._pins[name] += 1
        try:
            yield ref
        finally:
            with self._collection_lock:
                self._pins[name] -= 1
                if not self._pins[name]:
                    del self._pins[name]

    @contextmanager
    def open(self, ref: DataRef):
        with self.hold(ref):
            with _verified_stream(ref.size, self._disk_budget, lambda write: self._checked_copy(ref, write)) as verified:
                yield verified
