"""Operating-system resource hints and ceilings for trusted local workers."""
from contextlib import contextmanager, nullcontext
from os import name as _platform
import os
from pathlib import Path
import sys


_POSIX = {"cpu_seconds": "RLIMIT_CPU", "open_files": "RLIMIT_NOFILE",
          "file_size_bytes": "RLIMIT_FSIZE"}
FILE_LIMITS = ("open_files", "file_size_bytes")


def capabilities():
    profile = _os_capabilities()
    profile["worker_tree"] = {"nt": "windows-job", "posix": "posix-process-group"}.get(_platform)
    profile["file_scopes"] = {"os": [k for k in FILE_LIMITS if k in profile["limits"]],
                              "python": list(FILE_LIMITS)}
    return profile


def _os_capabilities():
    if _platform == "nt":
        return {"backend": "windows-job", "limits": ["cpu_seconds", "job_memory_bytes", "active_processes"],
                "cpu_time": "process-user", "kill_on_close": True}
    if _platform == "posix":
        import resource
        return {"backend": "posix", "limits": [k for k, v in _POSIX.items() if hasattr(resource, v)],
                "cpu_time": "process", "kill_on_close": False}
    return {"backend": "unsupported", "limits": [], "cpu_time": None, "kill_on_close": False}


def worker_job(limits):
    """Validate all requested measures before spawning, even on mixed requests."""
    if limits is None:
        limits = {}
    profile = capabilities()
    unsupported = sorted(set(limits) - set(profile["limits"]))
    if unsupported:
        raise NotImplementedError(f"Unsupported worker limits on {profile['backend']}: {', '.join(unsupported)}")
    if _platform == "nt":
        from ._windows import job
        return job(**limits)
    return nullcontext(None)


# A separate leader pins the group ID even if the worker has already
# exited. Only the leader signals its own private group, never a saved PID.
# stdin has exactly one writer, owned by the host. EOF covers os._exit too.
_GUARD = """
import os, signal
if os.getpid() != os.getpgrp():
    raise SystemExit(1)
os.write(1, b'1')
os.close(1)
try:
    os.read(0, 1)
finally:
    os.killpg(os.getpid(), signal.SIGKILL)
"""


@contextmanager
def worker_tree(limits, context):
    """Keep the worker and its ordinary subprocesses in one host-owned lifetime."""
    with worker_job(limits) as attach:
        if attach is not None or _platform != "posix":
            yield attach, None
            return

        import select
        import signal
        import subprocess
        from multiprocessing.spawn import get_executable

        admission = getattr(context._io, "admission", None)
        fd = getattr(admission, "machine_fd", None)
        # A duplicate keeps the original flock until the group is retired.
        with subprocess.Popen([get_executable(), "-IBS", "-c", _GUARD], process_group=0,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              pass_fds=() if fd is None else (fd,)) as guard:
            try:
                if not select.select([guard.stdout], [], [], 5)[0] or guard.stdout.read(1) != b"1":
                    raise RuntimeError("Cannot establish a private worker process group.")
                yield None, guard.pid
            finally:
                guard.stdin.close()
                try:
                    guard.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    guard.kill()
                    guard.wait()
                    raise RuntimeError("Worker group supervisor did not exit.") from None
            if guard.returncode != -signal.SIGKILL:
                raise RuntimeError("Worker group supervisor failed.")


def join_worker_tree(group):
    if group is not None:
        os.setpgid(0, group)


def apply_posix(limits):
    import resource
    for name, requested in limits.items():
        kind = getattr(resource, _POSIX[name])
        soft, hard = resource.getrlimit(kind)
        ceiling = min([requested] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
        resource.setrlimit(kind, (ceiling, ceiling))


def process_threads(pid):
    """Best-effort live thread count for a running direct worker, including idle threads."""
    try:
        if sys.platform == "darwin":
            from ._darwin import process_threads as read
            return read(pid)
        if _platform == "nt":
            from ._windows import thread_ids
            return len(thread_ids(pid)) or None
        if sys.platform.startswith("linux"):
            with Path(f"/proc/{pid}/status").open("rb") as stream:
                for line in stream:
                    if line.startswith(b"Threads:"):
                        count = int(line.partition(b":")[2])
                        return count if count > 0 else None
    except (OSError, ValueError, AttributeError, ImportError):
        pass
    return None


def physical_memory():
    if _platform == "nt":
        from ._windows import memory
        return memory()[0]
    pages = os.sysconf("SC_PHYS_PAGES")
    page = os.sysconf("SC_PAGE_SIZE")
    return pages * page if min(pages, page) > 0 else None


def memory_pressure():
    if _platform == "nt":
        from ._windows import memory
        return memory()[1]
    return None


def system_memory_pressure():
    if _platform == "nt":
        return memory_pressure()
    if sys.platform == "darwin":
        from ._darwin import memory_pressure as read
        return read()
    if sys.platform == "linux":
        return _linux_memory()
    return None


def available_memory():
    if _platform == "nt":
        from ._windows import available_memory as read
        return read()
    if sys.platform == "darwin":
        from ._darwin import available_memory as read
        return read()
    if sys.platform == "linux":
        return _linux_memory(available=True)


def _linux_memory(path=Path("/proc/meminfo"), *, available=False):
    fields = {}
    for row in path.read_bytes().splitlines():
        key, _, value = row.partition(b":")
        if key in (b"MemTotal", b"MemAvailable") and value.split():
            fields[key] = int(value.split()[0])
    total, free = fields.get(b"MemTotal", 0), fields.get(b"MemAvailable", -1)
    if total > 0 and 0 <= free <= total:
        return free * 1024 if available else 1 - free / total


def _linux_cpu(path=Path("/proc/stat")):
    with path.open("rb") as source:
        row = source.readline().split()
    if len(row) < 5 or row[0] != b"cpu":
        return None
    ticks = list(map(int, row[1:9]))  # guest time is included in user/nice
    return sum(ticks), sum(ticks[3:5])


def cpu_times():
    if _platform == "nt":
        from ._windows import cpu_times as read
        return read()
    if sys.platform == "darwin":
        from ._darwin import cpu_times as read
        return read()
    if sys.platform == "linux":
        return _linux_cpu()


def on_battery():
    if _platform == "nt":
        from ._windows import on_battery as read
        return read()
    if sys.platform == "darwin":
        from ._darwin import on_battery as read
        return read()
    if sys.platform == "linux":
        for source in Path("/sys/class/power_supply").iterdir():
            if (source / "type").read_bytes().strip() == b"Battery":
                status = (source / "status").read_bytes().strip()
                return {b"Discharging": True, b"Charging": False, b"Full": False}.get(status)


def fan_speed():
    """Return the busiest measured fan relative to its own reference, or None."""
    if sys.platform == "darwin":
        from ._darwin import fan_speed as read
        return read()
    if sys.platform == "linux":
        return _linux_fan()


def _linux_fan(root=Path("/sys/class/hwmon")):
    # A configured maximum is a reference for this channel, not a sound level.
    best = None
    for path in root.glob("hwmon*/fan[0-9]*_input"):
        stem = path.name.removesuffix("_input")
        try:
            fault = path.with_name(stem + "_fault")
            if fault.exists() and int(fault.read_bytes()):
                continue
            enabled = path.with_name(stem + "_enable")
            if enabled.exists() and not int(enabled.read_bytes()):
                continue
            maximum = int(path.with_name(stem + "_max").read_bytes())
            current = int(path.read_bytes())
        except (OSError, ValueError):
            continue
        if current >= 0 and maximum > 0 and (best is None or current * best[1] > best[0] * maximum):
            best = current, maximum
    return best


def _linux_temperature(root=Path("/sys/class/hwmon")):
    """Intel coretemp exposes millidegrees and, optionally, this channel's TjMax."""
    best = None
    for path in sorted(root.glob("hwmon*/temp[0-9]*_input")):
        stem = path.name.removesuffix("_input")
        try:
            if (path.parent / "name").read_bytes().strip() != b"coretemp":
                continue
            fault = path.with_name(stem + "_fault")
            if fault.exists() and int(fault.read_bytes()):
                continue
            current = int(path.read_bytes())
            if not 0 <= current <= 1000000:
                continue
        except (OSError, ValueError):
            continue
        try:
            critical = int(path.with_name(stem + "_crit").read_bytes())
            if not 0 < critical <= 1000000:
                critical = None
        except (OSError, ValueError):
            critical = None
        rank = (critical is None, critical - current if critical is not None else -current)
        if best is None or rank < best[0]:
            best = (rank, current / 1000, critical / 1000 if critical else None,
                    f"{path.parent.name}-{stem}")
    return best[1:] if best else None


def _linux_thermal(root=Path("/sys/class/thermal")):
    # Compare each zone only with its own configured trip points.
    peak = None
    levels = {b"passive": .5, b"hot": .95, b"critical": 1.}
    for zone in root.glob("thermal_zone*"):
        try:
            current = int((zone / "temp").read_bytes())
        except (OSError, ValueError):
            continue
        for path in zone.glob("trip_point_*_type"):
            try:
                level = levels.get(path.read_bytes().strip())
                if level is None:
                    continue
                threshold = int(path.with_name(path.name.removesuffix("type") + "temp").read_bytes())
            except (OSError, ValueError):
                continue
            if threshold > 0 and current >= 0:
                peak = max(peak or 0., level if current >= threshold else 0.)
    return peak


def thermal_pressure():
    if sys.platform == "linux":
        return _linux_thermal()


def performance_levels():
    """macOS performance-level names and physical counts in the OS-reported order."""
    if sys.platform != "darwin" or _platform != "posix":
        return ()
    try:
        import ctypes as c
    except ImportError:
        return ()
    query = c.CDLL(None).sysctlbyname
    query.argtypes = (c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t)
    query.restype = c.c_int

    def read(key, output):
        size = c.c_size_t(c.sizeof(output))
        if query(key.encode("ascii"), c.byref(output), c.byref(size), None, 0) != 0:
            raise OSError("CPU level information unavailable.")
        return output.value

    count = read("hw.nperflevels", c.c_int())
    if not 1 <= count <= 64:
        return ()
    levels = []
    for level in range(count):
        prefix = f"hw.perflevel{level}."
        name = read(prefix + "name", c.create_string_buffer(128)).decode("utf-8")
        cores = read(prefix + "physicalcpu", c.c_int())
        if not name or cores < 1:
            return ()
        levels.append((name, cores))
    return tuple(levels)


def _linux_quota(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Conservative whole-slot capacity from the visible cgroup v2 hierarchy."""
    try:
        rows = membership.read_bytes().splitlines()
    except OSError:
        rows = ()
    relative = next((os.fsdecode(row[4:]) for row in rows if row.startswith(b"0::/")), "")
    parts = Path(relative).parts
    directory = root
    if ".." not in parts and not Path(relative).is_absolute():
        directory = root.joinpath(*parts)
    cap = None
    while True:
        try:
            quota, period = (directory / "cpu.max").read_bytes().split()
            if quota != b"max":
                quota, period = int(quota), int(period)
                if quota > 0 and period > 0:
                    slots = max(1, quota // period)
                    cap = slots if cap is None else min(cap, slots)
        except (OSError, ValueError):
            pass
        if directory == root:
            return cap
        directory = directory.parent


def usable_cores():
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    if _platform == "nt":
        from ._windows import affinity
        try:
            mask_count = affinity()
        except OSError:
            return count
        return min(count, mask_count) if count and mask_count else count or mask_count
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        affinity_count = None
    quota = _linux_quota() if sys.platform == "linux" else None
    return min((v for v in (count, affinity_count, quota) if v), default=None)


def load_average():
    return os.getloadavg()[0] if _platform == "posix" else None


def _linux_metrics(stats=Path("/proc/self/statm"), profile=Path("/sys/firmware/acpi/platform_profile")):
    fields = {}
    try:
        resident = int(stats.read_bytes().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        if resident >= 0:
            fields["resident_bytes"] = resident
    except (OSError, ValueError, IndexError):
        pass
    try:
        mode = profile.read_bytes().strip()
        if mode in (b"low-power", b"balanced", b"performance", b"balanced-performance"):
            fields["low_power"] = mode == b"low-power"
    except OSError:
        pass
    return fields


def process_reader():
    """Create one optional, stateful process reader per local sampling session."""
    if sys.platform == "darwin":
        from ._darwin import ProcessCounters
        try:
            hybrid = {name for name, _ in performance_levels()} == {"Performance", "Efficiency"}
        except (OSError, ValueError, AttributeError):
            hybrid = False
        return ProcessCounters(hybrid).read
    if _platform == "nt":
        from ._windows import process_metrics
        return lambda now: process_metrics()
    if sys.platform == "linux":
        return lambda now: _linux_metrics()
    return None
