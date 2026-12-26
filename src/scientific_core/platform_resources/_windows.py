"""Native Windows resource probes and parent-owned, unnamed Job Objects."""
from contextlib import contextmanager
import ctypes as c
from functools import cache


class _Memory(c.Structure):
    _fields_ = [("length", c.c_uint32), ("load", c.c_uint32), ("total", c.c_uint64),
                ("available", c.c_uint64), ("page", c.c_uint64), ("available_page", c.c_uint64),
                ("virtual", c.c_uint64), ("available_virtual", c.c_uint64), ("extended", c.c_uint64)]


class _Basic(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", c.c_uint32),
                ("minimum", c.c_size_t), ("maximum", c.c_size_t), ("active", c.c_uint32),
                ("affinity", c.c_size_t), ("priority", c.c_uint32), ("scheduling", c.c_uint32)]


class _Extended(c.Structure):
    _fields_ = [("basic", _Basic), ("io_counters", c.c_uint64 * 6),
                ("process_memory", c.c_size_t), ("job_memory", c.c_size_t),
                ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]


_EXTENDED_LIMITS = 9
_PROCESS_TIME = 0x0002
_ACTIVE_PROCESS = 0x0008
_JOB_MEMORY = 0x0200
_KILL_ON_CLOSE = 0x2000


class _ThreadEntry(c.Structure):
    _fields_ = [("size", c.c_uint32), ("usage", c.c_uint32), ("tid", c.c_uint32),
                ("owner", c.c_uint32), ("base", c.c_int32), ("delta", c.c_int32),
                ("flags", c.c_uint32)]


@cache
def _thread_api():
    api = c.WinDLL("kernel32", use_last_error=True)
    handle, dword, boolean = c.c_void_p, c.c_uint32, c.c_int32
    for name, result, *args in (
        ("CreateToolhelp32Snapshot", handle, dword, dword),
        ("Thread32First", boolean, handle, c.POINTER(_ThreadEntry)),
        ("Thread32Next", boolean, handle, c.POINTER(_ThreadEntry)),
        ("OpenThread", handle, dword, boolean, dword),
        ("GetProcessIdOfThread", dword, handle),
        ("ResumeThread", dword, handle),
        ("CloseHandle", boolean, handle),
    ):
        function = getattr(api, name)
        function.restype, function.argtypes = result, args
    return api


def thread_ids(pid):
    api = _thread_api()
    snapshot = api.CreateToolhelp32Snapshot(4, 0)  # TH32CS_SNAPTHREAD
    if snapshot == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        matches = []
        entry = _ThreadEntry()
        entry.size = c.sizeof(entry)
        present = api.Thread32First(snapshot, c.byref(entry))
        while present:
            if entry.size >= 16 and entry.owner == pid:
                matches.append(entry.tid)
            entry.size = c.sizeof(entry)
            present = api.Thread32Next(snapshot, c.byref(entry))
        if c.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise c.WinError(c.get_last_error())
        return matches
    finally:
        api.CloseHandle(snapshot)


def resume_worker(pid):
    # Only the newly created suspended process may be resumed, after Job assignment.
    ids = thread_ids(pid)
    if len(ids) != 1:
        raise OSError("Cannot identify the suspended worker thread.")
    api = _thread_api()
    handle = _check(api.OpenThread(0x0802, False, ids[0]))  # QUERY_LIMITED_INFORMATION | SUSPEND_RESUME
    try:
        if api.GetProcessIdOfThread(handle) != pid or api.ResumeThread(handle) != 1:
            raise OSError("Cannot resume the assigned worker thread.")
    finally:
        api.CloseHandle(handle)


@cache
def _kernel():
    api = c.WinDLL("kernel32", use_last_error=True)
    handle, dword, boolean = c.c_void_p, c.c_uint32, c.c_int32
    mask = c.POINTER(c.c_size_t)
    for name, result, *args in (
        ("GetCurrentProcess", handle),
        ("GetActiveProcessorGroupCount", c.c_uint16),
        ("GetProcessAffinityMask", boolean, handle, mask, mask),
        ("GlobalMemoryStatusEx", boolean, c.POINTER(_Memory)),
        ("CreateJobObjectW", handle, c.c_void_p, c.c_wchar_p),
        ("SetInformationJobObject", boolean, handle, c.c_int, c.POINTER(_Extended), dword),
        ("AssignProcessToJobObject", boolean, handle, handle),
        ("CloseHandle", boolean, handle),
    ):
        function = getattr(api, name)
        function.restype, function.argtypes = result, args
    return api


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok


def _memory_status():
    status = _Memory(length=c.sizeof(_Memory))
    _check(_kernel().GlobalMemoryStatusEx(c.byref(status)))
    return status


def available_memory():
    status = _memory_status()
    return status.available if status.total and status.available <= status.total else None


def memory():
    status = _memory_status()
    return status.total or None, status.load / 100 if status.load <= 100 else None


class _ProcessMemory(c.Structure):
    _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                ("resident", c.c_size_t), ("quotas_and_pagefile", c.c_size_t * 6)]


class _Power(c.Structure):
    _fields_ = [("ac", c.c_ubyte), ("battery", c.c_ubyte), ("percent", c.c_ubyte),
                ("saver", c.c_ubyte), ("time", c.c_uint32), ("full", c.c_uint32)]


def cpu_times():
    idle, kernel, user = c.c_uint64(), c.c_uint64(), c.c_uint64()
    read = _kernel().GetSystemTimes
    read.argtypes, read.restype = [c.POINTER(c.c_uint64)] * 3, c.c_int32
    _check(read(c.byref(idle), c.byref(kernel), c.byref(user)))
    # GetSystemTimes includes idle ticks in kernel time.
    return kernel.value + user.value, idle.value


def _power_status(api):
    status = _Power()
    power = api.GetSystemPowerStatus
    power.argtypes, power.restype = [c.POINTER(_Power)], c.c_int32
    return status if power(c.byref(status)) else None


def on_battery():
    status = _power_status(_kernel())
    if status is not None and status.ac in (0, 1):
        return not status.ac


def process_metrics():
    # Optional entry points never affect the Job Object or affinity probes.
    api = _kernel()
    status = _power_status(api)
    fields = {}
    if status is not None and status.saver in (0, 1):
        fields["low_power"] = bool(status.saver)
    stats = _ProcessMemory(size=c.sizeof(_ProcessMemory))
    read = getattr(api, "K32GetProcessMemoryInfo", None)
    if read is not None:
        read.argtypes = [c.c_void_p, c.POINTER(_ProcessMemory), c.c_uint32]
        read.restype = c.c_int32
        if read(api.GetCurrentProcess(), c.byref(stats), stats.size):
            fields["resident_bytes"] = stats.resident
    return fields


def affinity():
    api = _kernel()
    # A primary-group mask alone cannot describe a multi-group machine.
    if api.GetActiveProcessorGroupCount() != 1:
        return None
    process, system = c.c_size_t(), c.c_size_t()
    _check(api.GetProcessAffinityMask(api.GetCurrentProcess(), c.byref(process), c.byref(system)))
    return process.value.bit_count() or None


@contextmanager
def job(*, cpu_seconds=None, job_memory_bytes=None, active_processes=None):
    """Keep the only job handle in the host until result delivery or cancellation."""
    info = _Extended()
    info.basic.flags = _KILL_ON_CLOSE
    if cpu_seconds is not None:
        ticks = cpu_seconds * 10_000_000
        if ticks > 2**63 - 1:
            raise ValueError("cpu_seconds exceeds the Windows time range.")
        info.basic.process_time = ticks
        info.basic.flags |= _PROCESS_TIME
    if job_memory_bytes is not None:
        if job_memory_bytes > c.c_size_t(-1).value:
            raise ValueError("job_memory_bytes exceeds the Windows size range.")
        info.job_memory = job_memory_bytes
        info.basic.flags |= _JOB_MEMORY
    if active_processes is not None:
        if active_processes > 2**32 - 1:
            raise ValueError("active_processes exceeds the Windows process count range.")
        info.basic.active = active_processes
        info.basic.flags |= _ACTIVE_PROCESS
    api = _kernel()
    handle = _check(api.CreateJobObjectW(None, None))
    try:
        _check(api.SetInformationJobObject(handle, _EXTENDED_LIMITS, c.byref(info), c.sizeof(info)))

        def attach(process_handle):
            _check(api.AssignProcessToJobObject(handle, process_handle))

        yield attach
    finally:
        _check(api.CloseHandle(handle))
