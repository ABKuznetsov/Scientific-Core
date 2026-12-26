"""Fan speed is a relative comfort signal. No sound recording or fan control."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AcousticBudget:
    """Optional comfort preferences. The target is a fraction of a fan's reference RPM."""
    mode: str = "balanced"
    target: float | None = None
    hysteresis: float = .10
    high_samples: int = 3
    cool_samples: int = 5

    def __post_init__(self):
        if self.mode not in ("balanced", "quiet", "performance"):
            raise ValueError("Invalid acoustic mode.")
        for value in (self.base_target, self.hysteresis):
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("Invalid fractional fan threshold.")
        if self.hysteresis >= self.base_target:
            raise ValueError("The recovery margin must be smaller than the target.")
        if any(type(n) is not int or n < 1 for n in (self.high_samples, self.cool_samples)):
            raise ValueError("Expected positive acoustic sample counts.")

    @property
    def base_target(self):
        return self.target if self.target is not None else (.65 if self.mode == "quiet" else .85)

    def _ceiling(self, capacity, battery, low_power):
        if self.mode != "quiet":
            return capacity
        divisor = 4 if low_power else 3 if battery else 2
        return max(1, capacity // divisor)


@dataclass(frozen=True, slots=True)
class AcousticStatus:
    """Soft ceiling before load, memory and other safety limits are applied."""
    timestamp: float
    mode: str
    power: str
    target: float | None
    fan_fraction: float | None
    fan_rpm: float | None
    fan_max_rpm: float | None
    slot_limit: int
    reason: str | None
    high: int = 0
    cool: int = 0
    reduced_to: int | None = None
    last_fan: float | None = None
    last_heat: float | None = None


def _fraction(rpm, maximum):
    if rpm is None and maximum is None:
        return None
    if (type(rpm) not in (int, float) or type(maximum) not in (int, float)
            or not 0 <= rpm < float("inf") or not 0 < maximum < float("inf")):
        raise ValueError("Expected a nonnegative fan speed and positive reference RPM.")
    return 1. if rpm >= maximum else rpm / maximum


def _step(budget, previous, reading, capacity, active, age, battery):
    stamp = reading.timestamp
    ratio = _fraction(reading.fan_rpm, reading.fan_max_rpm)
    power = ("low_power" if reading.low_power else "battery" if battery else
             "ac" if battery is False else "unknown")
    if budget.mode == "performance":
        return AcousticStatus(stamp, budget.mode, power, None, ratio, reading.fan_rpm,
                              reading.fan_max_rpm, capacity, None)

    warm = (reading.thermal_pressure or 0.) >= .5
    discount = {"low_power": .10, "battery": .05}.get(power, 0.) + (.05 if warm else 0.)
    target = max(budget.hysteresis, budget.base_target - discount)
    if previous is not None and not 0 < stamp - previous.timestamp <= age:
        previous = None
    high = previous.high if previous else 0
    cool = previous.cool if previous and previous.power == power else 0
    reduced = previous.reduced_to if previous else None
    last_fan = stamp if ratio is not None else previous.last_fan if previous else None
    last_heat = stamp if warm else previous.last_heat if previous else None
    limit = budget._ceiling(capacity, battery, reading.low_power)
    reason = "acoustic_quiet" if limit < capacity else None

    loud = ratio is not None and ratio >= target
    if warm or loud:
        # A previous cut needs to take effect on a new workload before the
        # next series begins. One long job must not consume several cuts.
        eligible = reduced is None or 0 < active <= reduced
        high, cool = (high + 1 if eligible else 0), 0
        if high >= budget.high_samples:
            reduced = max(1, min(limit, active or capacity) - 1)
            high = 0
            if warm:
                reduced = min(reduced, max(1, capacity // 2))
    else:
        high = 0
        required = budget.cool_samples * (2 if power in ("low_power", "battery") else 1)
        if last_fan is not None and stamp - last_fan > age:
            last_fan = None
        if reading.thermal_pressure is None and last_heat is not None and stamp - last_heat > age:
            last_heat = None
        if last_fan is None and last_heat is None:
            # Missing channels expire. Ordinary recovery still gates any increase.
            reduced = None
        below = ratio is not None and ratio <= target - budget.hysteresis
        if last_fan is None and reading.thermal_pressure is not None:
            below = reading.thermal_pressure < .4
        cool = cool + 1 if reduced is not None and below else 0
        if cool >= required:
            reduced, cool, last_heat = None, 0, None
    if reduced is not None and reduced <= limit:
        limit = reduced
        reason = "acoustic_heat" if warm else "acoustic_fan" if loud else "acoustic_hold"
    return AcousticStatus(stamp, budget.mode, power, target, ratio, reading.fan_rpm,
                          reading.fan_max_rpm, limit, reason, high, cool, reduced, last_fan, last_heat)
