"""Host-driven feedback. No sampler threads, system services or external sends."""
from contextvars import Context
from dataclasses import dataclass, field
from math import isfinite
from threading import Lock
import time
from typing import Callable, Protocol

from .frames import FrameTiming
from .acoustics import AcousticBudget, _fraction, _step
from .guidance import Temperature, SensorStatus, _advance, _anticipate, _forecast, _heat_cap


# Use one clock for generating, comparing and expiring telemetry across
# processes. On some runtimes monotonic() only advances every 10-16 ms.
def _sample_clock():
    counter = time.get_clock_info("perf_counter")
    if (counter.monotonic and not counter.adjustable
            and counter.resolution < time.get_clock_info("monotonic").resolution):
        return time.perf_counter
    return time.monotonic


monotonic = _sample_clock()


def _number(value, *, positive=False):
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("Expected a finite nonnegative measurement.")


@dataclass(frozen=True, slots=True)
class Telemetry:
    timestamp: float = field(default_factory=monotonic)
    load: float | None = None
    memory_pressure: float | None = None
    io_pressure: float | None = None
    throttled: bool | None = None
    on_battery: bool | None = None
    throughput: float | None = None
    latency_ms: float | None = None
    available_slots: int | None = None
    thermal_pressure: float | None = None
    power_watts: float | None = None
    active_slots: int | None = None
    workload: str | None = None
    low_power: bool | None = None
    cpu_cores: float | None = None
    performance_cores: float | None = None
    efficiency_cores: float | None = None
    footprint_bytes: int | None = None
    resident_bytes: int | None = None
    gc_pause_ms: float | None = None
    gc_fraction: float | None = None
    frame: FrameTiming | None = None
    available_memory_bytes: int | None = None
    fan_rpm: float | None = None
    fan_max_rpm: float | None = None
    temperature: Temperature | None = None
    sensors: SensorStatus | None = None

    @staticmethod
    def now():
        """Clock in seconds for producers supplying an explicit local timestamp."""
        return monotonic()

    def __post_init__(self):
        if self.temperature is not None and type(self.temperature) is not Temperature:
            raise TypeError("Expected Temperature.")
        if self.sensors is not None and type(self.sensors) is not SensorStatus:
            raise TypeError("Expected SensorStatus.")
        _fraction(self.fan_rpm, self.fan_max_rpm)
        if self.frame is not None and type(self.frame) is not FrameTiming:
            raise TypeError("Expected FrameTiming.")
        _number(self.timestamp)
        for value in (self.load, self.memory_pressure, self.io_pressure, self.thermal_pressure,
                      self.gc_fraction):
            if value is not None:
                _number(value)
                if value > 1:
                    raise ValueError("Expected normalized pressure.")
        for value in (self.throughput, self.latency_ms, self.power_watts, self.cpu_cores,
                      self.performance_cores, self.efficiency_cores, self.gc_pause_ms):
            if value is not None:
                _number(value)
        for value in (self.footprint_bytes, self.resident_bytes, self.available_memory_bytes):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Invalid memory reading.")
        for value in (self.throttled, self.on_battery, self.low_power):
            if value is not None and type(value) is not bool:
                raise TypeError("Expected a boolean hardware signal.")
        if self.available_slots is not None and (type(self.available_slots) is not int or self.available_slots < 1):
            raise ValueError("Invalid available slot count.")
        if self.active_slots is not None and (type(self.active_slots) is not int or self.active_slots < 0):
            raise ValueError("Invalid active slot count.")
        if self.workload is not None and (type(self.workload) is not str or not self.workload):
            raise ValueError("Invalid workload identifier.")


class TelemetryProvider(Protocol):
    def __call__(self) -> Telemetry: ...


@dataclass(frozen=True, slots=True)
class Policy:
    mode: str = "fixed"
    fallback_slots: int = 1
    max_age: float = 10.0
    interval: float = 1.0
    recovery_samples: int = 3
    target_latency_ms: float = 100
    custom: Callable[[Telemetry, int], int] | None = None
    max_cpu_cores: float | None = None
    max_power_watts: float | None = None
    max_footprint_bytes: int | None = None
    gc_budget_ms: float = 1000 / 60 * .2
    acoustic: AcousticBudget | None = None

    def __post_init__(self):
        if self.acoustic is not None and (type(self.acoustic) is not AcousticBudget or self.mode == "fixed"):
            raise ValueError("A local acoustic budget needs a sampled policy.")
        if self.mode not in ("fixed", "performance", "balanced", "eco", "custom"):
            raise ValueError("Unknown resource policy.")
        if any(type(n) is not int or n < 1 for n in (self.fallback_slots, self.recovery_samples)):
            raise ValueError("Invalid fallback or recovery count.")
        _number(self.max_age, positive=True)
        _number(self.interval)
        _number(self.target_latency_ms, positive=True)
        _number(self.gc_budget_ms, positive=True)
        for value in (self.max_cpu_cores, self.max_power_watts):
            if value is not None:
                _number(value, positive=True)
        if self.max_footprint_bytes is not None and (
                type(self.max_footprint_bytes) is not int or self.max_footprint_bytes < 1):
            raise ValueError("Expected a positive process footprint budget.")
        if (self.mode == "custom") != callable(self.custom):
            raise TypeError("Custom policies require a callable.")


@dataclass(frozen=True, slots=True)
class Decision:
    slots: int
    reason: str
    timestamp: float | None


class Controller:
    def __init__(self, limit, policy):
        self.policy = Policy() if policy is None else policy
        if type(self.policy) is not Policy or self.policy.fallback_slots > limit:
            raise ValueError("Invalid policy or fallback above the host limit.")
        self.limit = limit if self.policy.mode != "eco" else max(1, (limit + 1) // 2)
        self._lock = Lock()
        self._sampling = Lock()
        self._last = None
        self._decision = self._reset("missing")

    def _reset(self, reason):
        self._guidance = None
        self._acoustic = None
        self._pressure = None
        self._gc_peak = self._gc_fraction = 0
        self._good = 0
        self._throughput = None
        self._profile = None
        self._changed = float("-inf")
        if self.policy.mode == "fixed":
            return Decision(self.limit, "fixed", None)
        return Decision(min(self.limit, self.policy.fallback_slots), reason, None)

    def _expire(self):
        stamp = self._decision.timestamp
        if stamp is not None and monotonic() - stamp > self.policy.max_age:
            self._decision = self._reset("stale")

    def current(self):
        with self._lock:
            self._expire()
            return self._decision

    def pressure(self):
        with self._lock:
            self._expire()
            return self._pressure

    def acoustic(self):
        with self._lock:
            self._expire()
            return self._acoustic

    def frame_budget_ms(self, target):
        _number(target, positive=True)
        with self._lock:
            self._expire()
            # Peak and duty cycle describe the same collections. Reserve once,
            # for future work only. Never charge elapsed worker or render time.
            debit = max(self._gc_peak, target * self._gc_fraction)
            return max(target / 2, target - debit)

    def sample(self, provider):
        if self.policy.mode == "fixed":
            return self.current()
        if not self._sampling.acquire(blocking=False):
            raise RuntimeError("Sampling is already in progress.")
        try:
            return self._sample(provider)
        finally:
            self._sampling.release()

    def _sample(self, provider):
        before = self.current()
        policy = self.policy
        reason, target = None, None
        try:
            data = Context().run(provider)
            if type(data) is not Telemetry:
                reason = "missing"
            elif not 0 <= monotonic() - data.timestamp <= policy.max_age:
                reason = "stale"
            elif self._last is not None and data.timestamp <= self._last:
                return self.current()
            elif all(x is None for x in (data.load, data.memory_pressure, data.io_pressure,
                                         data.throttled, data.throughput, data.latency_ms,
                                         data.available_slots, data.thermal_pressure, data.low_power,
                                         data.cpu_cores, data.power_watts, data.footprint_bytes, data.resident_bytes,
                                         data.gc_pause_ms, data.gc_fraction, data.on_battery, data.frame,
                                         data.temperature, data.fan_rpm if policy.acoustic else None)):
                reason = "missing"
            elif policy.custom:
                target = Context().run(policy.custom, data, before.slots)
                if type(target) is not int or target < 1:
                    reason = "invalid_policy"
        except Exception:
            reason = "provider_error"
        with self._lock:
            now = monotonic()
            if reason or now - data.timestamp > policy.max_age:
                self._decision = self._reset(reason or "stale")
                return self._decision
            self._last = data.timestamp
            if before.timestamp is not None and now - before.timestamp > policy.max_age:
                before = self._reset("stale")
            slots = before.slots
            cap = min(self.limit, data.available_slots or self.limit, target or self.limit)
            if data.on_battery and policy.mode == "balanced":
                cap = min(cap, max(1, self.limit // 2))
            acoustic_reason = None
            if policy.acoustic is not None:
                status = _step(policy.acoustic, self._acoustic, data, self.limit,
                               data.active_slots or 0, policy.max_age, data.on_battery)
                self._guidance = _advance(self._guidance, data, status, policy.max_age)
                forecast = _forecast(self._guidance)
                status = self._acoustic = _anticipate(status, forecast, data.active_slots, slots)
                cap, acoustic_reason = _heat_cap(forecast, data.active_slots, cap, status.mode == "performance")
                if status.slot_limit < cap:
                    cap, acoustic_reason = status.slot_limit, status.reason
            elif (data.temperature and data.temperature.limit_kind in ("device", "os")
                  and data.temperature.celsius >= data.temperature.limit_c):
                cap, acoustic_reason = 1, "thermal"
            self._gc_peak = data.gc_pause_ms or 0
            self._gc_fraction = data.gc_fraction or 0
            pressures = (("memory", data.memory_pressure), ("io", data.io_pressure),
                         ("thermal", data.thermal_pressure), ("load", data.load))
            high = 0.95 if policy.mode == "performance" else 0.85
            reason = next((name for name, value in pressures if (value or 0) >= high), None)
            if acoustic_reason == "thermal" and not reason:
                reason = "thermal"
            gc_busy = self._gc_peak >= policy.gc_budget_ms or self._gc_fraction >= .2
            footprint = data.footprint_bytes if data.footprint_bytes is not None else data.resident_bytes
            budgets = (("memory", footprint, policy.max_footprint_bytes),
                       ("power", data.power_watts, policy.max_power_watts),
                       ("cpu", data.cpu_cores, policy.max_cpu_cores))
            cool = all((value or 0) <= high - 0.15 for _, value in pressures)
            for name, value, limit in budgets:
                if limit is not None and value is not None:
                    if value >= limit:
                        reason = reason or name
                    if value > .9 * limit:
                        cool = False
            # Retain the signal even when the slot controller is in its settling interval.
            self._pressure = "throttled" if data.throttled else reason
            profile = (data.active_slots, data.workload)
            if data.throttled:
                reason = "throttled"
            elif (not reason and not gc_busy and max(data.latency_ms or 0, data.frame.cpu_ms if data.frame else 0)
                  > policy.target_latency_ms
                  and (data.cpu_cores is None or data.cpu_cores > 1)):
                reason = "latency"
            elif (not reason and not gc_busy and profile == self._profile and self._throughput and data.throughput is not None
                  and data.throughput < self._throughput * 0.8):
                reason = "throughput"
            self._profile = profile
            self._throughput = None if data.active_slots == 0 or gc_busy else data.throughput
            self._good = self._good + 1 if cool and not reason and not gc_busy else 0
            recovery = policy.recovery_samples * (2 if data.low_power and policy.mode == "balanced" else 1)
            if cap < slots:
                slots, reason = cap, acoustic_reason or "capacity"
            elif now - self._changed < policy.interval:
                reason = "settling"
            elif reason:
                slots = max(1, slots - 1)
            elif gc_busy:
                reason = "gc"
            elif self._good >= recovery and slots < cap:
                slots, reason = slots + 1, "recovery"
            else:
                reason = "steady"
            if slots != before.slots:
                self._changed, self._good = now, 0
                self._throughput = None
            self._decision = Decision(slots, reason, data.timestamp)
            return self._decision
