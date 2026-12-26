"""Local storage primitives shared by journals, sealed copies and update controllers."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, sleep


@dataclass(frozen=True, slots=True)
class StorageCapabilities:
    backend: str
    locking: bool
    directory_sync: bool
    write_through_replace: bool
    sealed_files: bool


def capabilities():
    """Implementation capabilities. Filesystem and hardware durability are host properties."""
    if os.name == "nt":
        return StorageCapabilities("windows", True, False, True, True)
    if os.name == "posix":
        return StorageCapabilities("posix", True, hasattr(os, "O_DIRECTORY"), False, hasattr(os, "pread"))
    return StorageCapabilities("unsupported", False, False, False, False)


@contextmanager
def file_lock(path, *, shared=False, wait=False, _existing=False, _pass_fd=False):
    """Lock a stable sidecar. A lock conflict is distinct from other I/O failures."""
    with path.open("r+b" if _existing else "a+b") as stream:
        if os.name == "nt":
            from ._windows import lock
            with lock(stream, shared, wait):
                yield
        elif os.name == "posix":
            import fcntl
            flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, flags if wait else flags | fcntl.LOCK_NB)
            # POSIX flock survives a duplicate held by a worker supervisor.
            # Closing the last descriptor releases it, including on host death.
            yield stream.fileno() if _pass_fd else None
        else:
            raise NotImplementedError("Unsupported file locking.")


JOURNAL_LOCK = ".sc-journal.lock"


class StorageBusy(TimeoutError):
    """Another owner held the publication lock past the caller's deadline."""


def _validate_timeout(timeout):
    if timeout is not None and (type(timeout) not in (int, float) or
                                not 0 <= timeout <= 1e308 or not isfinite(timeout)):
        raise ValueError("Expected finite nonnegative lock wait seconds or None.")


@contextmanager
def journal_lock(root, *, timeout=None):
    """Wait for a cooperating owner. A zero timeout still permits one attempt."""
    _validate_timeout(timeout)
    with ExitStack() as held:
        if os.name == "nt":
            def acquire(wait):
                held.enter_context(file_lock(root / JOURNAL_LOCK, wait=wait))
        else:
            if not capabilities().directory_sync:
                raise NotImplementedError("Unsupported durable journal.")
            # Older POSIX writers lock the directory itself.
            import fcntl
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            held.callback(os.close, fd)

            def acquire(wait):
                fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)

        if timeout is None:
            acquire(True)
        else:
            from ..transport.disk import _checkpoint
            end = monotonic() + timeout
            while True:
                _checkpoint()
                try:
                    acquire(False)
                    break
                except BlockingIOError:
                    remaining = end - monotonic()
                    if remaining <= 0:
                        raise StorageBusy("Storage publication lock is busy.") from None
                    sleep(min(remaining, .02))
        yield


def probe_storage(directory):
    """Exercise exclusion and durable replacement in a disposable child on this volume."""
    with TemporaryDirectory(dir=directory, prefix=".sc-probe-") as name:
        root = Path(name)
        target = root / "probe"
        with journal_lock(root, timeout=0):
            try:
                with journal_lock(root, timeout=0):
                    raise OSError("Storage lock did not exclude another handle.")
            except StorageBusy:
                pass
            for value in (b"old", b"new"):
                pending = root / "next"
                with pending.open("xb") as stream:
                    if stream.write(value) != len(value):
                        raise OSError("Incomplete storage probe.")
                    sync_file(stream)
                replace(pending, target)
                sync_directory(root)
                if target.read_bytes() != value:
                    raise OSError("Storage probe readback failed.")
        support = capabilities()
        return {"backend": support.backend, "locking": True, "replacement": True,
                "directory_sync": support.directory_sync,
                "write_through_replace": support.write_through_replace}


def sync_file(stream):
    stream.flush()
    if os.name == "nt":
        from ._windows import flush
        flush(stream)
    else:
        os.fsync(stream.fileno())


def replace(source, target):
    """A same-volume replacement. Never delete the destination to clear contention."""
    if os.name == "nt":
        from ._windows import move
        move(source, target)
    else:
        os.replace(source, target)


def sync_directory(path):
    if os.name == "nt":
        # Durability is requested on the file and move. No directory fsync on Win32.
        return
    if not capabilities().directory_sync:
        raise NotImplementedError("Unsupported directory synchronization.")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def private_copy(directory, held):
    """Only the read-only capability survives a successful context exit."""
    if os.name == "nt":
        from ._windows import private_handles
        with private_handles(directory, held) as pair:
            yield pair
    else:
        with NamedTemporaryFile(dir=directory) as output:
            reader = held.enter_context(open(output.name, "rb"))
            yield output, reader


def read_at(reader, size, offset):
    """The owner serializes reads and close for each generation."""
    if os.name == "nt":
        # The unbuffered read-only descriptor is private to the locked generation.
        reader.seek(offset)
        return reader.read(size)
    return os.pread(reader.fileno(), size, offset)
