"""Cooperative disk accounting for verified local resolver streams."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from io import BufferedIOBase
from os import SEEK_END
from pathlib import Path
from tempfile import TemporaryFile
from threading import RLock


_task_io = ContextVar("scientific_task_io", default=None)


class TemporaryDiskQuotaExceeded(RuntimeError):
    """The host cannot admit this temporary copy under its current limits."""

    def __init__(self, resource, requested, available):
        self.resource = resource
        self.requested = requested
        self.available = available
        super().__init__(f"Temporary {resource} quota exceeded. Requested {requested}, available {available}.")


@dataclass(frozen=True, slots=True)
class TemporaryDiskUsage:
    limit: int
    max_files: int | None
    reserved: int
    active_files: int
    peak_reserved: int
    peak_files: int
    denied: int

    @property
    def available(self):
        return self.limit - self.reserved


class TemporaryDiskBudget:
    """One host-owned limit on logical bytes and file slots across resolvers."""

    def __init__(self, limit, *, max_files=None, directory=None):
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative temporary byte limit.")
        if max_files is not None and (type(max_files) is not int or max_files < 0):
            raise ValueError("Expected a nonnegative temporary file limit.")
        self._limit = limit
        self._max_files = max_files
        self._directory = None if directory is None else Path(directory).absolute()
        self._lock = RLock()
        self._reserved = self._files = self._peak_reserved = self._peak_files = self._denied = 0

    @property
    def limit(self):
        return self._limit

    @property
    def directory(self):
        return self._directory

    def usage(self):
        with self._lock:
            return TemporaryDiskUsage(self.limit, self._max_files, self._reserved, self._files,
                                      self._peak_reserved, self._peak_files, self._denied)

    def _adjust(self, size, files):
        # Caller holds the disk lock and has checked both dimensions.
        self._reserved += size
        self._files += files
        self._peak_reserved = max(self._peak_reserved, self._reserved)
        self._peak_files = max(self._peak_files, self._files)

    @contextmanager
    def _reserve(self, size):
        with self._lock:
            available = self.limit - self._reserved
            if size > available:
                self._denied += 1
                raise TemporaryDiskQuotaExceeded("bytes", size, available)
            if self._max_files is not None and self._files >= self._max_files:
                self._denied += 1
                raise TemporaryDiskQuotaExceeded("files", 1, 0)
            self._adjust(size, 1)
        try:
            yield
        finally:
            with self._lock:
                self._adjust(-size, -1)


class _ReadOnlyCopy(BufferedIOBase):
    """Expose normal binary reads and seeks without writable access to the reservation."""

    def __init__(self, stream, release):
        self._stream = stream
        self._release = release

    def readable(self):
        return self._stream.readable()

    def seekable(self):
        return self._stream.seekable()

    def tell(self):
        return self._stream.tell()

    def seek(self, offset, whence=0):
        return self._stream.seek(offset, whence)

    def read(self, size=-1):
        return self._stream.read(size)

    def read1(self, size=-1):
        return self._stream.read1(size)

    def readinto(self, buffer):
        return self._stream.readinto(buffer)

    def readinto1(self, buffer):
        return self._stream.readinto1(buffer)

    def readline(self, size=-1):
        return self._stream.readline(size)

    def close(self):
        if not self.closed:
            try:
                super().close()
            finally:
                self._release()


def _checkpoint():
    # Transport also participates in constructing the runtime and revision types.
    from ..runtime.context import _active

    context = _active.get()
    if context is not None:
        context.checkpoint()


@contextmanager
def _verified_stream(size, budget, populate):
    """Populate and validate privately. Only a completed copy may reach the caller."""
    _checkpoint()
    io = _task_io.get()
    if io is not None:
        if budget is not None and budget is not io.host.disk:
            raise ValueError("Resolver uses a different managed disk budget.")
        budget = io.disk
    with ExitStack() as resources:
        if budget is not None:
            resources.enter_context(budget._reserve(size))
        directory = None if budget is None else budget.directory
        target = resources.enter_context(TemporaryFile(dir=directory))
        written = 0

        def write(data):
            nonlocal written
            _checkpoint()
            if len(data) > size - written:
                raise ValueError("Content exceeds declared logical length.")
            if target.write(data) != len(data):
                raise OSError("Short write to temporary copy.")
            written += len(data)
            _checkpoint()

        populate(write)
        if written != size:
            raise ValueError("Content shorter than declared logical length.")
        target.flush()
        if target.seek(0, SEEK_END) != size:
            raise OSError("Incomplete temporary copy.")
        target.seek(0)
        _checkpoint()
        if budget is None:
            yield target
        else:
            # Explicit early close and context exit both finish the lease exactly once.
            with _ReadOnlyCopy(target, resources.close) as stream:
                if io is not None:
                    io.streams.add(stream)
                    resources.callback(io.streams.discard, stream)
                yield stream
