"""Optional readings for the current process. Imported only by an explicit sampler."""
import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
from math import isfinite
import os
import struct


class _TaskInfo(c.Structure):
    # struct proc_taskinfo, sys/proc_info.h
    _fields_ = [("sizes_and_times", c.c_uint64 * 6), ("policy_and_counters", c.c_int32 * 9),
                ("threads", c.c_int32), ("running", c.c_int32), ("priority", c.c_int32)]


@lru_cache(maxsize=1)
def _pidinfo():
    call = c.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    call.argtypes = [c.c_int, c.c_int, c.c_uint64, c.c_void_p, c.c_int]
    call.restype = c.c_int
    return call


def process_threads(pid):
    info = _TaskInfo()
    size = _pidinfo()(pid, 4, 0, c.byref(info), c.sizeof(info))
    return info.threads if size == c.sizeof(info) and info.threads > 0 else None


def _fan_value(kind, data):
    if kind == b"flt " and len(data) == 4:
        value, = struct.unpack("<f", data)
        if isfinite(value) and value >= 0:
            return value
    if kind == b"fpe2" and len(data) == 2:
        return int.from_bytes(data, "big") / 4
    if kind == b"ui8 " and len(data) == 1:
        return data[0]


class _FanMessage(c.Structure):
    # Optional AppleSMC user client. Only key metadata and read requests.
    _fields_ = [("key", c.c_uint32), ("reserved", c.c_ubyte * 24),
                ("length", c.c_uint32), ("kind", c.c_uint32), ("attributes", c.c_uint32),
                ("result", c.c_uint8), ("status", c.c_uint8), ("command", c.c_uint8),
                ("index", c.c_uint32), ("payload", c.c_ubyte * 32)]


def _read_fan_key(call, handle, key):
    request = _FanMessage(key=int.from_bytes(key, "big"))
    for command in (9, 5):
        request.command = command
        reply = _FanMessage()
        length = c.c_size_t(c.sizeof(reply))
        if (call(handle, 2, c.byref(request), c.sizeof(request), c.byref(reply), c.byref(length))
                or length.value != c.sizeof(reply) or reply.result):
            return None
        if command == 9:
            if reply.length not in (1, 2, 4):
                return None
            request.length = reply.length
            kind = reply.kind.to_bytes(4, "big")
    return _fan_value(kind, bytes(reply.payload[:request.length]))


def fan_speed():
    """Best-effort tachometer readings. Never request fan targets or change hardware state."""
    if c.sizeof(_FanMessage) != 80:
        return None
    io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    port, ptr = c.c_uint32, c.c_void_p
    io.IOServiceMatching.argtypes, io.IOServiceMatching.restype = [c.c_char_p], ptr
    io.IOServiceGetMatchingService.argtypes, io.IOServiceGetMatchingService.restype = [port, ptr], port
    io.IOObjectRelease.argtypes = io.IOServiceClose.argtypes = [port]
    io.IOServiceOpen.argtypes = [port, port, c.c_uint32, c.POINTER(port)]
    call = io.IOConnectCallStructMethod
    call.argtypes = [port, c.c_uint32, ptr, c.c_size_t, ptr, c.POINTER(c.c_size_t)]
    match = io.IOServiceMatching(b"AppleSMC")
    service = io.IOServiceGetMatchingService(0, match) if match else 0
    if not service:
        return None
    handle = port()
    try:
        task = port.in_dll(c.CDLL(None), "mach_task_self_")
        result = io.IOServiceOpen(service, task, 0, c.byref(handle))
        if result & 0xFFFFFFFF in (0xE00002C1, 0xE00002E2):
            raise PermissionError("Fan sensor access denied.")
        if result:
            return None
    finally:
        io.IOObjectRelease(service)
    try:
        count = _read_fan_key(call, handle, b"FNum")
        if count == 0:
            raise FileNotFoundError("No fans reported.")
        if not count or count != int(count) or count > 10:
            return None
        best = None
        for i in range(int(count)):
            speed = _read_fan_key(call, handle, f"F{i}Ac".encode())
            maximum = _read_fan_key(call, handle, f"F{i}Mx".encode())
            if speed is not None and maximum and (best is None or speed * best[1] > best[0] * maximum):
                best = speed, maximum
        return best
    finally:
        io.IOServiceClose(handle)


@lru_cache(maxsize=1)
def _temperature_api():
    # Optional IOKit SPI on Apple silicon. Cache function bindings only.
    if os.uname().machine != "arm64":
        raise NotImplementedError
    io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    p, index, i = c.c_void_p, c.c_long, c.c_int
    for lib, name, result, args in (
        (io, "IOHIDEventSystemClientCreate", p, [p]),
        (io, "IOHIDEventSystemClientSetMatching", None, [p, p]),
        (io, "IOHIDEventSystemClientCopyServices", p, [p]),
        (io, "IOHIDServiceClientCopyProperty", p, [p, p]),
        (io, "IOHIDServiceClientCopyEvent", p, [p, i, p, i]),
        (io, "IOHIDEventGetFloatValue", c.c_double, [p, i]),
        (cf, "CFRelease", None, [p]),
        (cf, "CFStringCreateWithCString", p, [p, c.c_char_p, c.c_uint32]),
        (cf, "CFStringGetCString", c.c_bool, [p, p, index, c.c_uint32]),
        (cf, "CFStringGetTypeID", c.c_ulong, []),
        (cf, "CFGetTypeID", c.c_ulong, [p]),
        (cf, "CFArrayGetCount", index, [p]),
        (cf, "CFArrayGetValueAtIndex", p, [p, index]),
        (cf, "CFNumberCreate", p, [p, index, p]),
        (cf, "CFDictionaryCreate", p, [p, p, p, index, p, p]),
    ):
        if not hasattr(lib, name):
            raise NotImplementedError
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return io, cf


def pmu_temperature():
    """Maximum of available PMU tdie readings. No assumption about junction temperature."""
    io, cf = _temperature_api()
    utf8 = 0x08000100
    with ExitStack() as stack:
        def own(item):
            if not item:
                raise OSError("Sensor service unavailable.")
            stack.callback(cf.CFRelease, item)
            return item

        def string(key):
            return own(cf.CFStringCreateWithCString(None, key, utf8))

        client = own(io.IOHIDEventSystemClientCreate(None))
        keys = (c.c_void_p * 2)(string(b"PrimaryUsagePage"), string(b"PrimaryUsage"))
        values = (c.c_void_p * 2)(*(own(cf.CFNumberCreate(None, 9, c.byref(c.c_int(v))))
                                    for v in (0xff00, 5)))
        match = own(cf.CFDictionaryCreate(None, keys, values, 2,
                    c.addressof(c.c_byte.in_dll(cf, "kCFTypeDictionaryKeyCallBacks")),
                    c.addressof(c.c_byte.in_dll(cf, "kCFTypeDictionaryValueCallBacks"))))
        io.IOHIDEventSystemClientSetMatching(client, match)
        services = own(io.IOHIDEventSystemClientCopyServices(client))
        product = string(b"Product")
        name = c.create_string_buffer(256)
        peak = None
        for index in range(cf.CFArrayGetCount(services)):
            service = cf.CFArrayGetValueAtIndex(services, index)
            label = io.IOHIDServiceClientCopyProperty(service, product)
            if not label:
                continue
            if (cf.CFGetTypeID(own(label)) != cf.CFStringGetTypeID()
                    or not cf.CFStringGetCString(label, name, len(name), utf8)
                    or not name.value.startswith(b"PMU tdie")):
                continue
            event = io.IOHIDServiceClientCopyEvent(service, 15, None, 0)
            if event:
                value = io.IOHIDEventGetFloatValue(own(event), 15 << 16)
                if 0 < value < 256 and (peak is None or value > peak):
                    peak = value
        return peak


def _processor_ticks(lib, task, port):
    # PROCESSOR_CPU_LOAD_INFO returns four natural_t counters per CPU in
    # caller-owned Mach memory. HOST_CPU_LOAD_INFO can repeat cached totals
    # across several short polling intervals on an otherwise busy machine.
    read, release = lib.host_processor_info, lib.vm_deallocate
    uint = c.c_uint
    words = c.POINTER(uint)
    read.argtypes = [uint, c.c_int, words, c.POINTER(words), words]
    release.argtypes = [uint, c.c_void_p, c.c_size_t]
    cpus, ticks, count = uint(), words(), uint()
    if read(port, 2, c.byref(cpus), c.byref(ticks), c.byref(count)):
        return None
    try:
        if not ticks or not cpus.value or count.value != 4 * cpus.value:
            raise OSError("Invalid CPU counter layout.")
        values = ticks[:count.value]
        return sum(values), sum(values[2::4])
    finally:
        if ticks and release(task, ticks, count.value * c.sizeof(uint)):
            raise OSError("Cannot release CPU counter buffer.")


def cpu_times():
    """Aggregate user, system, idle and nice ticks for the whole host."""
    lib = c.CDLL(None)
    lib.mach_host_self.restype = c.c_uint
    task = c.c_uint.in_dll(lib, "mach_task_self_")
    port = lib.mach_host_self()
    try:
        sample = _processor_ticks(lib, task, port)
        if sample is not None:
            return sample
        ticks = (c.c_uint * 4)()
        count = c.c_uint(4)
        if lib.host_statistics(port, 3, ticks, c.byref(count)) or count.value != 4:
            raise OSError("CPU counters unavailable.")
        return sum(ticks), ticks[2]
    finally:
        lib.mach_port_deallocate(task, port)


def available_memory():
    """Approximate reclaimable headroom. Speculative pages are already in free_count."""
    lib = c.CDLL(None)
    lib.mach_host_self.restype = c.c_uint
    port = lib.mach_host_self()
    try:
        # HOST_VM_INFO64. All revisions start with free, active, inactive and wired.
        values = (c.c_uint64 * 64)()
        count = c.c_uint(c.sizeof(values) // c.sizeof(c.c_uint32))
        if lib.host_statistics64(port, 4, values, c.byref(count)) or count.value < 4:
            return None
        pages = c.cast(values, c.POINTER(c.c_uint32))
        return (pages[0] + pages[2]) * os.sysconf("SC_PAGE_SIZE")
    finally:
        lib.mach_port_deallocate(c.c_uint.in_dll(lib, "mach_task_self_"), port)


def memory_pressure():
    level = c.c_int()
    size = c.c_size_t(c.sizeof(level))
    if c.CDLL(None).sysctlbyname(b"kern.memorystatus_vm_pressure_level", c.byref(level),
                               c.byref(size), None, 0):
        return None
    return {1: 0., 2: .9, 4: 1.}.get(level.value)


def on_battery():
    io = c.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    io.IOPSCopyPowerSourcesInfo.restype = c.c_void_p
    io.IOPSGetProvidingPowerSourceType.argtypes = [c.c_void_p]
    io.IOPSGetProvidingPowerSourceType.restype = c.c_void_p
    cf.CFRelease.argtypes, cf.CFRelease.restype = [c.c_void_p], None
    cf.CFStringGetCString.argtypes = [c.c_void_p, c.c_char_p, c.c_long, c.c_uint32]
    cf.CFStringGetCString.restype = c.c_bool
    info = io.IOPSCopyPowerSourcesInfo()
    if not info:
        return None
    try:
        name = io.IOPSGetProvidingPowerSourceType(info)
        buf = c.create_string_buffer(64)
        if name and cf.CFStringGetCString(name, buf, len(buf), 0x08000100):
            return {b"Battery Power": True, b"AC Power": False}.get(buf.value)
    finally:
        cf.CFRelease(info)


class _Usage(c.Structure):
    # Darwin sys/resource.h, RUSAGE_INFO_V6. Keep the complete 464-byte ABI,
    # including the trailing reserved fields. Older kernels can reject flavor 6.
    _fields_ = [
        ("uuid", c.c_uint8 * 16),
        ("user", c.c_uint64), ("system", c.c_uint64),
        ("_wakeups_to_wired", c.c_uint64 * 4),
        ("resident", c.c_uint64),
        ("footprint", c.c_uint64),
        ("_start_to_flags", c.c_uint64 * 28),
        ("user_p", c.c_uint64), ("system_p", c.c_uint64),
        ("_counters", c.c_uint64 * 2),
        ("energy_nj", c.c_uint64),
        ("_rest", c.c_uint64 * 15),
    ]


def _power_state():
    # objc_msgSend needs the exact signature of each selector on Apple silicon.
    c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = c.c_void_p
    for fn in (objc.objc_getClass, objc.sel_registerName):
        fn.argtypes = [c.c_char_p]
        fn.restype = ptr
    selector = objc.sel_registerName

    def message(result, *extra):
        return c.CFUNCTYPE(result, ptr, ptr, *extra)(("objc_msgSend", objc))

    obj = message(ptr)
    integer = message(c.c_long)
    flag = message(c.c_bool)
    responds = message(c.c_bool, ptr)
    drain = message(None)
    pool_class = objc.objc_getClass(b"NSAutoreleasePool")
    info_class = objc.objc_getClass(b"NSProcessInfo")
    if not pool_class or not info_class:
        raise OSError("Foundation unavailable.")
    new, release = selector(b"new"), selector(b"drain")
    shared = selector(b"processInfo")
    supported = selector(b"respondsToSelector:")
    thermal = selector(b"thermalState")
    low = selector(b"isLowPowerModeEnabled")

    def read():
        pool = obj(pool_class, new)
        try:
            info = obj(info_class, shared)
            state = integer(info, thermal) if responds(info, supported, thermal) else None
            mode = flag(info, low) if responds(info, supported, low) else None
            # Categorical pressure, never a temperature or proof of throttling.
            return {0: 0., 1: .5, 2: .95, 3: 1.}.get(state), mode
        finally:
            drain(pool, release)

    return read


class ProcessCounters:
    def __init__(self, hybrid):
        lib = c.CDLL(None)
        self._usage = lib.proc_pid_rusage
        self._usage.argtypes = [c.c_int, c.c_int, c.POINTER(_Usage)]
        self._usage.restype = c.c_int
        self._clock = lib.mach_absolute_time
        self._clock.argtypes = []
        self._clock.restype = c.c_uint64
        self._hybrid = hybrid
        self._previous = None
        try:
            self._power = _power_state()
        except (AttributeError, OSError):
            self._power = None

    def read(self, now):
        fields = {}
        if self._power is not None:
            fields["thermal_pressure"], fields["low_power"] = self._power()
        r = _Usage()
        if self._usage(os.getpid(), 6, c.byref(r)):
            self._previous = None
            return fields
        ticks = self._clock()
        fields["footprint_bytes"] = r.footprint or None
        fields["resident_bytes"] = r.resident or None
        previous, self._previous = self._previous, (now, ticks, r)
        if previous is None:
            return fields
        then, start, old = previous
        total = r.user + r.system - old.user - old.system
        fast = r.user_p + r.system_p - old.user_p - old.system_p
        if ticks > start and total >= 0:
            fields["cpu_cores"] = total / (ticks - start)
            if self._hybrid and 0 <= fast <= total:
                fields["performance_cores"] = fast / (ticks - start)
                fields["efficiency_cores"] = (total - fast) / (ticks - start)
        if now > then and r.energy_nj > old.energy_nj:
            fields["power_watts"] = (r.energy_nj - old.energy_nj) / 1e9 / (now - then)
        return fields
