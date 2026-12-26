"""Synchronous Windows file handles. No native libraries shipped with the wheel."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from functools import cache
import os
from pathlib import Path
from tempfile import gettempdir
from time import sleep
from uuid import uuid4


class _Overlapped(c.Structure):
    _fields_ = (("internal", c.c_size_t), ("internal_high", c.c_size_t),
                ("offset", w.DWORD), ("offset_high", w.DWORD), ("event", w.HANDLE))


@cache
def _kernel():
    dll = c.WinDLL("kernel32", use_last_error=True)
    pointer = c.POINTER(_Overlapped)
    signatures = {
        "LockFileEx": (w.BOOL, w.HANDLE, w.DWORD, w.DWORD, w.DWORD, w.DWORD, pointer),
        "UnlockFileEx": (w.BOOL, w.HANDLE, w.DWORD, w.DWORD, w.DWORD, pointer),
        "FlushFileBuffers": (w.BOOL, w.HANDLE),
        "MoveFileExW": (w.BOOL, w.LPCWSTR, w.LPCWSTR, w.DWORD),
        "CreateFileW": (w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE),
        "GetCurrentProcess": (w.HANDLE,),
        "DuplicateHandle": (w.BOOL, w.HANDLE, w.HANDLE, w.HANDLE, c.POINTER(w.HANDLE), w.DWORD, w.BOOL, w.DWORD),
        "CloseHandle": (w.BOOL, w.HANDLE),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(dll, name)
        fn.restype = result
        fn.argtypes = args
    return dll


def _handle(stream):
    import msvcrt
    return msvcrt.get_osfhandle(stream.fileno())


@contextmanager
def lock(stream, shared, wait):
    api = _kernel()
    handle = _handle(stream)
    offset = _Overlapped()
    flags = (0 if shared else 2) | (0 if wait else 1)
    if not api.LockFileEx(handle, flags, 0, 1, 0, c.byref(offset)):
        code = c.get_last_error()
        if code == 33:  # ERROR_LOCK_VIOLATION
            raise BlockingIOError("Another process owns the storage lock.")
        raise c.WinError(code)
    try:
        yield
    finally:
        if not api.UnlockFileEx(handle, 0, 1, 0, c.byref(offset)):
            raise c.WinError(c.get_last_error())


def flush(stream):
    if not _kernel().FlushFileBuffers(_handle(stream)):
        raise c.WinError(c.get_last_error())


def move(source, target):
    api = _kernel()
    for delay in (.01, .02, .04, .08, .16, None):
        # MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH. No cross-volume copy.
        if api.MoveFileExW(os.fspath(source), os.fspath(target), 0x1 | 0x8):
            return
        code = c.get_last_error()
        if code not in (5, 32, 33) or delay is None:
            raise c.WinError(code)
        sleep(delay)


def _stream(handle, writable):
    import msvcrt
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_RDWR if writable else os.O_RDONLY))
    except BaseException:
        _kernel().CloseHandle(handle)
        raise
    try:
        return os.fdopen(fd, "w+b" if writable else "rb", buffering=0)
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def private_handles(directory, held):
    api = _kernel()
    name = Path(directory or gettempdir()) / (".sc-" + uuid4().hex)
    # CREATE_NEW, no sharing, FILE_FLAG_DELETE_ON_CLOSE. No pathname reopen.
    handle = api.CreateFileW(str(name), 0xC0010000, 0, None, 1, 0x04000000, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    with _stream(handle, True) as output:
        process = api.GetCurrentProcess()
        reader = w.HANDLE()
        # FILE_GENERIC_READ. Only this reduced-rights duplicate outlives the writer.
        if not api.DuplicateHandle(process, handle, process, c.byref(reader), 0x00120089, False, 0):
            raise c.WinError(c.get_last_error())
        yield output, held.enter_context(_stream(reader.value, False))
