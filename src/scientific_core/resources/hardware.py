"""Versioned host adapters, explicit unknowns and non-executing placement plans."""
from contextvars import Context
from dataclasses import dataclass, field, replace
import os
import platform
import shutil
import sys

from .budget import Reservation, Resources
from .policy import Telemetry, _number
from .. import platform_resources
from ..contracts.families import FamilyRef
from ..identity.keys import _check_identifier


HARDWARE_FAMILY = FamilyRef("scientific-core.hardware", 1)
TELEMETRY_FAMILY = FamilyRef("scientific-core.telemetry", 1)


@dataclass(frozen=True, slots=True)
class Device:
    name: str
    kind: str
    available: bool | None = None
    memory_bytes: int | None = None
    capabilities: tuple[str, ...] = ()
    architecture: str | None = None
    physical_cores: int | None = None
    logical_cores: int | None = None
    usable_cores: int | None = None
    shared_memory: bool | None = None
    numa_node: int | None = None
    performance_levels: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        _check_identifier(self.name, "Device")
        _check_identifier(self.kind, "Device class")
        if type(self.capabilities) is not tuple:
            raise TypeError("Expected an immutable tuple of capabilities.")
        for item in self.capabilities:
            _check_identifier(item, "Capability")
        if self.architecture is not None:
            _check_identifier(self.architecture, "Architecture")
        for value in (self.available, self.shared_memory):
            if value is not None and type(value) is not bool:
                raise TypeError("Invalid hardware flag.")
        for value in (self.memory_bytes, self.physical_cores, self.logical_cores,
                      self.usable_cores, self.numa_node):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid hardware quantity.")
        if type(self.performance_levels) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
                or not pair[0] or type(pair[1]) is not int or pair[1] < 1
                for pair in self.performance_levels):
            raise ValueError("Expected performance-level names and positive physical counts.")


@dataclass(frozen=True, slots=True)
class Hardware:
    system: str
    devices: tuple[Device, ...]
    failures: int
    disk_free_bytes: int | None


def _probe(operation):
    try:
        return operation()
    except (AttributeError, ImportError, OSError, ValueError, NotImplementedError):
        return None


def discover(*providers, directory=None):
    """Probe only local standard-library hints and explicitly trusted adapters."""
    levels = _probe(platform_resources.performance_levels) or ()
    cpu = Device("cpu", "cpu", True, _probe(platform_resources.physical_memory),
                 architecture=_probe(platform.machine) or None, logical_cores=os.cpu_count(),
                 physical_cores=sum(count for _, count in levels) or None, performance_levels=levels,
                 usable_cores=_probe(platform_resources.usable_cores))
    devices = {cpu.name: cpu}
    failures = 0
    for provider in providers:
        try:
            values = Context().run(provider)
            if type(values) is not tuple or any(type(d) is not Device for d in values):
                raise TypeError("Invalid device batch.")
            batch = {d.name: d for d in values}
            if len(batch) != len(values) or devices.keys() & batch.keys():
                raise ValueError("Duplicate hardware name.")
        except Exception:
            failures += 1
        else:
            devices.update(batch)
    free = None if directory is None else _probe(lambda: shutil.disk_usage(directory).free)
    return Hardware(sys.platform, tuple(devices.values()), failures, free)


def local_telemetry():
    """Normalized one-minute load average, when available. Not CPU utilization."""
    available = _probe(platform_resources.usable_cores)
    cores = available or os.cpu_count()
    average = _probe(platform_resources.load_average)
    load = min(1.0, average / cores) if cores and average is not None else None
    return Telemetry(load=load, available_slots=available,
                     memory_pressure=_probe(platform_resources.memory_pressure))


@dataclass(frozen=True, slots=True)
class Implementation:
    name: str
    device: str
    contract: str
    dtype: str
    precision: str
    resources: Resources
    compute_ms: float
    prepare_ms: float = 0
    transfer_ms: float = 0
    requires: tuple[str, ...] = ()
    cost_source: str = "host"
    shared_input: bool = False

    def __post_init__(self):
        if type(self.shared_input) is not bool or self.shared_input and self.device == "cpu":
            raise ValueError("Shared input requires an accelerator implementation.")
        if type(self.requires) is not tuple:
            raise TypeError("Expected immutable requirements.")
        for name in (self.name, self.device, self.contract, self.dtype, self.precision,
                     self.cost_source, *self.requires):
            _check_identifier(name, "Implementation")
        if type(self.resources) is not Resources or not self.resources.slots:
            raise ValueError("Expected a request with at least one slot.")
        if self.device != "cpu" and self.device not in dict(self.resources.units):
            raise ValueError("An accelerator must charge its named capacity.")
        for value in (self.compute_ms, self.prepare_ms, self.transfer_ms):
            _number(value)
        _number(self.compute_ms + self.prepare_ms + self.transfer_ms)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    options: tuple[Implementation, ...]
    location: str | None
    input_reservation: Reservation | None = field(default=None, repr=False)
    automatic_width: bool = False

    def __post_init__(self):
        if (type(self.options) is not tuple or not self.options or
                any(type(item) is not Implementation for item in self.options)):
            raise ValueError("No compatible implementation.")
        if self.location is not None:
            _check_identifier(self.location, "Location")
        if type(self.automatic_width) is not bool or (self.automatic_width and
                any(i.device != "cpu" for i in self.options)):
            raise ValueError("Automatic widths require CPU alternatives.")
        if self.input_reservation is not None:
            if type(self.input_reservation) is not Reservation:
                raise TypeError("Expected an existing host memory reservation.")
            request = self.input_reservation.request
            if not request.memory_bytes or request != Resources(memory_bytes=request.memory_bytes):
                raise ValueError("Expected a nonempty memory-only input reservation.")
        if any(i.shared_input for i in self.options) and (
                self.location != "cpu" or self.input_reservation is None):
            raise ValueError("A mapped implementation requires reserved CPU input.")
        if (len({item.name for item in self.options}) != len(self.options) or
                len({(i.contract, i.dtype, i.precision) for i in self.options}) != 1):
            raise ValueError("Ambiguous or incompatible alternatives.")

    def cost(self, item):
        local = item.device == self.location or item.shared_input
        return item.compute_ms + item.prepare_ms + (0 if local else item.transfer_ms)


@dataclass(frozen=True, slots=True)
class BatchTiming:
    """Elapsed time of the parallel phase at an effective configured worker ceiling."""
    workers: int
    jobs: int
    seconds: float

    def __post_init__(self):
        if type(self.workers) is not int or type(self.jobs) is not int or not 1 <= self.workers <= self.jobs:
            raise ValueError("Expected a worker ceiling and the size of the series.")
        _number(self.seconds, positive=True)


@dataclass(frozen=True, slots=True)
class BatchEstimate:
    workers: int
    fifo_seconds: float
    measured_seconds: float | None
    samples: int


@dataclass(frozen=True, slots=True)
class BatchPlan:
    workers: int
    limits: Resources
    seconds: float
    reason: str
    rows: tuple[BatchEstimate, ...]


def _plan_batch(group, durations, slots, memory_bytes, max_workers, workload, timings, fixed_seconds, tolerance):
    from heapq import heapreplace
    from statistics import median
    from .execution import WORKLOADS
    if (type(slots) is not int or slots < 1 or type(memory_bytes) is not int or memory_bytes < 0
            or max_workers is not None and (type(max_workers) is not int or max_workers < 1)
            or type(workload) is not str or workload not in WORKLOADS):
        raise ValueError("Invalid batch resources.")
    _number(fixed_seconds)
    _number(tolerance)
    durations = tuple(durations)
    if not durations or tolerance > 1:
        raise ValueError("Expected a nonempty series and a relative tolerance from zero to one.")
    for seconds in durations:
        _number(seconds, positive=True)
    count = len(durations)
    cpu = min(group.limits.slots, group._host._width(workload))
    ram = group.limits.memory_bytes
    if group.machine is not None:
        cpu = min(cpu, group.machine.limits.slots)
        ram = min(ram, group.machine.limits.memory_bytes)
    cap = min(count, max_workers or count, cpu // slots, ram // memory_bytes if memory_bytes else count)
    if not cap:
        raise ValueError("No worker fits the permanent resource limits.")
    samples = {}
    for sample in timings:
        if type(sample) is not BatchTiming or sample.jobs != count:
            raise ValueError("Expected trials for the same series size.")
        samples.setdefault(sample.workers, []).append(sample.seconds)
    # Never compare observations with an idealized simulation that assumes no contention.
    rows, measured, fifo = [], {}, {}
    for n in range(1, cap + 1):
        loads = [0.] * n
        for seconds in durations:
            heapreplace(loads, loads[0] + seconds)
        fifo[n] = fixed_seconds + max(loads)
        _number(fifo[n], positive=True)
        times = samples.get(n, ())
        observed = fixed_seconds + median(times) if times else None
        if times:
            _number(observed, positive=True)
        if len(times) >= 2:
            measured[n] = observed
        rows.append(BatchEstimate(n, fifo[n], observed, len(times)))
    use_trials = len(measured) >= 2
    costs = measured if use_trials else fifo
    threshold = min(costs.values()) * (1 + tolerance)
    n = min(k for k in costs if costs[k] <= threshold)
    return BatchPlan(n, replace(group.limits, slots=n * slots), costs[n],
                     "measured" if use_trials else "fifo", tuple(rows))


def cpu_widths(widths, *, memory_bytes=0, per_slot_bytes=0):
    """Prefer the widest feasible, caller-approved width of one equivalent CPU worker."""
    widths = tuple(widths)
    if (not widths or any(type(n) is not int or n < 1 for n in widths)
            or len(set(widths)) != len(widths)):
        raise ValueError("Expected distinct positive CPU widths.")
    if any(type(n) is not int or n < 0 for n in (memory_bytes, per_slot_bytes)):
        raise ValueError("Expected nonnegative working memory sizes.")
    return ExecutionPlan(tuple(
        Implementation(f"cpu-{n}", "cpu", "cpu_width", "native", "exact",
                       Resources(n, memory_bytes + n * per_slot_bytes), 0., cost_source="automatic_width")
        for n in sorted(widths, reverse=True)), "cpu", automatic_width=True)


@dataclass(frozen=True, slots=True)
class CpuTiming:
    """Elapsed seconds, optional total CPU seconds and their system-mode part."""
    slots: int
    seconds: float
    units: float = 1.
    cpu_seconds: float | None = None
    system_seconds: float | None = None

    def __post_init__(self):
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("Expected the positive granted CPU width.")
        _number(self.seconds, positive=True)
        _number(self.units, positive=True)
        _number(self.seconds / self.units, positive=True)
        if self.cpu_seconds is not None:
            _number(self.cpu_seconds)
            _number(self.cpu_seconds / self.seconds / self.slots)
            _number(self.cpu_seconds / self.units)
        if self.system_seconds is not None:
            _number(self.system_seconds)
            _number(self.system_seconds / self.units)
            if self.cpu_seconds is not None and self.system_seconds > self.cpu_seconds:
                raise ValueError("System CPU seconds cannot exceed total CPU seconds.")

    @classmethod
    def from_report(cls, report, *, units=1., cpu_seconds=None, system_seconds=None):
        """Use actual run time and the grant. Queue wait is excluded."""
        from .execution import ResourceReport
        if type(report) is not ResourceReport or report.status != "completed":
            raise ValueError("Expected a successful managed task report.")
        if report.yield_count:
            raise ValueError("A task that released CPU during a wait cannot calibrate a fixed width.")
        if report.native and (report.native.over_limit or report.native.unobserved
                              or report.native.min_limit != report.granted.slots
                              or report.native.max_limit != report.granted.slots):
            raise ValueError("Native worker width was unobserved or inconsistent with the grant.")
        return cls(report.granted.slots, report.run_ns / 1e9, units, cpu_seconds, system_seconds)


@dataclass(frozen=True, slots=True)
class CpuEstimate:
    slots: int
    samples: int
    seconds_per_unit: float | None
    utilization: float | None
    speedup: float | None
    parallel_efficiency: float | None
    system_seconds_per_unit: float | None
    user_seconds_per_unit: float | None


@dataclass(frozen=True, slots=True)
class CpuCalibration:
    plan: ExecutionPlan
    rows: tuple[CpuEstimate, ...]
    preferred_slots: int | None
    reason: str
    forward_ratio: float | None = None
    reverse_ratio: float | None = None


def _paired_choice(samples, widths, tolerance):
    """Compare wide/narrow elapsed time separately for both trial orders."""
    from statistics import median
    if len(widths) != 2 or len(samples) % 2:
        raise ValueError("Expected complete pairs for exactly two CPU widths.")
    narrow, wide = sorted(widths)
    ratios = {narrow: [], wide: []}
    for i in range(0, len(samples), 2):
        first, second = samples[i:i+2]
        if first.slots == second.slots or first.units != second.units:
            raise ValueError("A pair requires distinct widths and equal work.")
        ratio = first.seconds / second.seconds if first.slots == wide else second.seconds / first.seconds
        _number(ratio, positive=True)
        ratios[first.slots].append(ratio)
    forward, reverse = (median(ratios[n]) if ratios[n] else None for n in (narrow, wide))
    if forward is None or reverse is None:
        return None, "incomplete", forward, reverse
    winners = {narrow if ratio * (1 + tolerance) >= 1 else wide for ratio in (forward, reverse)}
    if len(winners) != 1:
        return None, "order_sensitive", forward, reverse
    return winners.pop(), "paired", forward, reverse


def calibrate_cpu(plan, timings, *, tolerance=.05, paired=False):
    """Rank CPU widths by elapsed time per unit or paired trials in both orders."""
    from statistics import median
    if type(plan) is not ExecutionPlan or not plan.automatic_width or type(paired) is not bool:
        raise ValueError("Expected a CPU width plan and a boolean paired flag.")
    _number(tolerance)
    if tolerance > 1:
        raise ValueError("Expected a relative tolerance from zero to one.")
    options = {i.resources.slots: i for i in plan.options}
    if len(options) != len(plan.options):
        raise ValueError("Each CPU width must identify one implementation.")
    samples = tuple(timings)
    grouped = {n: [] for n in options}
    for sample in samples:
        if type(sample) is not CpuTiming or sample.slots not in options:
            raise ValueError("Expected timings for approved CPU widths.")
        grouped[sample.slots].append(sample)
    costs = {n: median(s.seconds / s.units for s in group) for n, group in grouped.items() if group}
    rows = []
    for n in sorted(options):
        group = grouped[n]
        speedup = costs[1] / costs[n] if min(len(grouped.get(1, ())), len(group)) >= 3 else None
        busy = [s.cpu_seconds / s.seconds / n for s in group if s.cpu_seconds is not None]
        system = [s.system_seconds / s.units for s in group if s.system_seconds is not None]
        user = [(s.cpu_seconds - s.system_seconds) / s.units for s in group
                if s.cpu_seconds is not None and s.system_seconds is not None]
        rows.append(CpuEstimate(n, len(group), costs.get(n), median(busy) if busy else None,
                                speedup, speedup / n if speedup is not None else None,
                                median(system) if system else None, median(user) if user else None))
    forward = reverse = None
    if paired:
        preferred, reason, forward, reverse = _paired_choice(samples, options, tolerance)
    elif all(len(group) >= 3 for group in grouped.values()):
        best = min(costs.values())
        preferred = min(n for n, cost in costs.items() if cost <= best * (1 + tolerance))
        reason = "median"
    else:
        preferred, reason = None, "incomplete"
    if preferred is None:
        return CpuCalibration(plan, tuple(rows), None, reason, forward, reverse)
    order = sorted(options, key=lambda n: (n != preferred, costs[n], n))
    ranked = tuple(replace(options[n], cost_source="cpu_timing") for n in order)
    return CpuCalibration(replace(plan, options=ranked), tuple(rows), preferred, reason, forward, reverse)


def plan(hardware, implementations, *, contract, dtype, precision, location=None, limits=None,
         input_reservation=None):
    """Rank trusted alternatives. A shared implementation certifies this input is mapped."""
    available = {d.name: d for d in hardware.devices if d.available is True}
    choices = []
    for item in implementations:
        if type(item) is not Implementation:
            raise TypeError("Expected Implementation.")
        if (item.contract, item.dtype, item.precision) != (contract, dtype, precision):
            continue
        device = available.get(item.device)
        if device is None or not set(item.requires).issubset(device.capabilities):
            continue
        if item.shared_input and (device.shared_memory is not True or location != "cpu"
                                  or input_reservation is None):
            continue
        if limits is not None and item.resources.exceeds(limits):
            continue
        choices.append(item)
    result = ExecutionPlan(tuple(choices), location, input_reservation)
    return ExecutionPlan(tuple(sorted(choices, key=lambda x: (result.cost(x), x.name))),
                         location, input_reservation)
