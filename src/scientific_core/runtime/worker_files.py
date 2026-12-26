"""Cooperative stream ceilings inside an opt-in, dedicated Python worker."""
import builtins
from contextlib import ExitStack, contextmanager
import errno
import io
from operator import index
import os
from stat import S_ISREG
from threading import RLock
from weakref import ref


class WorkerFileLimitExceeded(OSError):
    """A managed open, write or truncate would exceed the worker's file limit."""

    def __init__(self, resource, limit, requested):
        self.resource, self.limit, self.requested = resource, limit, requested
        code = errno.EMFILE if resource == "open_files" else errno.EFBIG
        super().__init__(code, f"Worker {resource} limit {limit}, requested {requested}.")

    def __reduce__(self):
        return type(self), (self.resource, self.limit, self.requested)


class _Raw(io.FileIO):
    """Check encoded bytes at the last layer before the filesystem."""

    def __init__(self, budget, file, mode, closefd, opener):
        self._budget = budget
        self._append = "a" in mode
        self._bounded = False
        budget.reserve(self)
        try:
            super().__init__(file, mode, closefd=closefd, opener=opener)
            if budget.size is not None and self.writable():
                self._bounded = S_ISREG(os.fstat(self.fileno()).st_mode)
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._budget.lock:
            try:
                super().close()
            finally:
                self._budget.handles.pop(id(self), None)

    def write(self, data):
        if not self._bounded:
            return super().write(data)
        # A view pins resizable buffers. nbytes also handles multi-byte elements.
        with memoryview(data) as view, self._budget.lock:
            if view.nbytes:
                start = os.fstat(self.fileno()).st_size if self._append else self.tell()
                self._budget.check_size(start + view.nbytes)
            return super().write(view)

    def truncate(self, size=None):
        with self._budget.lock:
            end = self.tell() if size is None else index(size)
            if self._bounded:
                self._budget.check_size(end)
            return super().truncate(end)

    # A concurrent seek or read on a shared update stream must not change
    # the position between the size check and the write.
    def seek(self, offset, whence=0):
        with self._budget.lock:
            return super().seek(offset, whence)

    def read(self, size=-1):
        if not self._bounded:
            return super().read(size)
        with self._budget.lock:
            return super().read(size)

    def readall(self):
        if not self._bounded:
            return super().readall()
        with self._budget.lock:
            return super().readall()

    def readinto(self, buffer):
        if not self._bounded:
            return super().readinto(buffer)
        with self._budget.lock:
            return super().readinto(buffer)


class _Files:
    def __init__(self, *, open_files=None, file_size_bytes=None):
        self.count, self.size = open_files, file_size_bytes
        self.lock = RLock()
        self.handles = {}
        self.failure = None
        self.finished = False

    def deny(self, resource, limit, requested):
        # Keep only numbers and the resource name, never a traceback or path.
        if self.failure is None:
            self.failure = (resource, limit, requested)
        raise WorkerFileLimitExceeded(resource, limit, requested)

    def reserve(self, raw):
        with self.lock:
            if self.finished:
                raise RuntimeError("Worker file scope is closed.")
            if self.count is not None and len(self.handles) >= self.count:
                self.deny("open_files", self.count, len(self.handles) + 1)
            # Reserve before opening a file in destructive modes such as 'w'.
            self.handles[id(raw)] = (ref(raw), None)

    def check_size(self, end):
        if end > self.size:
            self.deny("file_size_bytes", self.size, end)

    def open(self, file, mode="r", buffering=-1, encoding=None, errors=None,
             newline=None, closefd=True, opener=None):
        binary = "b" in mode
        if len(set(mode)) != len(mode) or binary and "t" in mode:
            raise ValueError("Invalid file mode.")
        if binary and any(value is not None for value in (encoding, errors, newline)):
            raise ValueError("Text options require text mode.")
        buffering = index(buffering)
        if not binary and buffering == 0:
            raise ValueError("Unbuffered text streams are unsupported.")
        raw = _Raw(self, file, mode.replace("t", ""), closefd, opener)
        try:
            stream = raw
            if buffering != 0:
                size = io.DEFAULT_BUFFER_SIZE if buffering <= 1 else buffering
                if raw.writable() and raw.readable():
                    stream = io.BufferedRandom(raw, size)
                elif raw.writable():
                    stream = io.BufferedWriter(raw, size)
                else:
                    stream = io.BufferedReader(raw, size)
                if not binary:
                    stream = io.TextIOWrapper(stream, encoding, errors, newline,
                                              line_buffering=buffering == 1)
                    stream.mode = mode
            with self.lock:
                if self.finished:
                    raise RuntimeError("Worker file scope is closed.")
                self.handles[id(raw)] = (ref(raw), ref(stream))
            return stream
        except BaseException:
            raw.close()
            raise

    def finish(self):
        with self.lock:
            self.finished = True
            live = tuple(self.handles.values())
        with ExitStack() as cleanup:
            for raw, outer in live:
                for weak in (raw, outer):
                    if weak is not None and (stream := weak()) is not None:
                        cleanup.callback(stream.close)


@contextmanager
def worker_files(limits):
    """Called only by spawn targets, once for each invocation or batch item."""
    if not limits:
        yield
        return
    files = _Files(**limits)
    original, original_io = builtins.open, io.open
    try:
        builtins.open = io.open = files.open
        try:
            yield
        finally:
            files.finish()
    finally:
        builtins.open, io.open = original, original_io
        # A swallowed write error or an implicit close must not publish success.
        if files.failure is not None:
            raise WorkerFileLimitExceeded(*files.failure)
