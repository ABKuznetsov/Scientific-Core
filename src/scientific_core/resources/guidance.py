"""Small, causal forecasts from comparable machine readings."""
from dataclasses import asdict, dataclass, replace
from math import isfinite
from statistics import median, fmean

_HORIZON = 8.


@dataclass(frozen=True, slots=True)
class Temperature:
    """One named channel in Celsius. A supplied threshold must refer to that channel."""
    celsius: float
    limit_c: float | None = None
    limit_kind: str = "unknown"
    sensor: str = "external"

    def __post_init__(self):
        if (type(self.sensor) is not str or not self.sensor.isascii() or not 1 <= len(self.sensor) <= 48
                or not all(c.isalnum() or c in "-_." for c in self.sensor)):
            raise ValueError("Expected a short temperature channel identifier.")
        if self.limit_kind not in (("unknown",) if self.limit_c is None else ("policy", "device", "os")):
            raise ValueError("Specify the source of the temperature threshold.")
        for value in (self.celsius,) if self.limit_c is None else (self.celsius, self.limit_c):
            if type(value) not in (int, float) or not -273.15 <= value <= 1000:
                raise ValueError("Invalid thermal sensor reading.")


@dataclass(frozen=True, slots=True)
class SensorStatus:
    fan: str = "unavailable"
    temperature: str = "unavailable"
    thermal: str = "unavailable"
    cpu: str = "unavailable"
    memory: str = "unavailable"
    power: str = "unavailable"

    def __post_init__(self):
        for value in (self.fan, self.temperature, self.thermal, self.cpu, self.memory, self.power):
            if value not in ("ok", "unavailable", "unsupported", "denied", "invalid", "error", "warming",
                             "absent", "disabled"):
                raise ValueError("Invalid sensor status.")


@dataclass(frozen=True, slots=True)
class Trend:
    value: float
    limit: float | None
    limit_kind: str
    samples: int
    headroom: float | None
    rate_per_s: float | None
    projected: float | None
    eta_s: float | None
    method: str | None = None
    verified: int = 0
    mae: float | None = None
    hold_mae: float | None = None

    @property
    def approaching(self):
        return self.eta_s is not None and 0 < self.eta_s <= _HORIZON


@dataclass(frozen=True, slots=True)
class ThermalForecast:
    fan: Trend | None
    temperature: Trend | None
    sensor: str | None
    horizon_s: float = _HORIZON


def _trend(series, *, smooth=False):
    if not series:
        return None
    points = series["points"]
    limit = series["limit"]
    value = points[-1][1]
    margin = None if limit is None else limit - value
    eta = 0. if margin is not None and margin <= 0 else None
    rate = projected = None
    if len(points) == 4 and points[-1][0] - points[0][0] >= 3:
        slopes = [(b - a) / (t1 - t0) for (t0, a), (t1, b) in zip(points, points[1:])]
        # A reversal, a single spike or a flat channel cannot anticipate a crossing.
        rate = median(slopes) if min(slopes) > 0 or max(slopes) < 0 else 0.
        # A thermal transient can flatten rapidly. Do not extrapolate faster than
        # the latest interval. Smooth stationary sensor noise for display only.
        if smooth and abs(rate) > abs(slopes[-1]):
            rate = slopes[-1]
        projected = (median(p[1] for p in points[-3:]) if smooth and not rate
                     else value + rate * _HORIZON)
        if not isfinite(projected):
            rate = projected = None
        elif margin is not None and margin > 0 and rate > 0 and projected >= limit:
            eta = margin / rate
    return Trend(value, limit, series["kind"], len(points), margin, rate, projected, eta,
                 "trend" if projected is not None else None)


def _calibrate(series, previous):
    """Compare past eight-second forecasts with the first reading up to one second late."""
    stamp, actual = series["points"][-1]
    errors = previous.get("errors", [])[:]
    pending = []
    for due, candidates, prediction in previous.get("pending", []):
        if due > stamp:
            pending.append([due, candidates, prediction])
        elif stamp - due <= 1:
            errors.append([abs(actual - v) for v in (*candidates, prediction)])
    errors = errors[-16:]
    trend = _trend(series, smooth=True)
    if trend.projected is not None:
        level = fmean(v for _, v in series["points"])
        candidates = [trend.projected, actual, (actual + level) / 2]
        # A small advantage over a smoothed level is poor evidence of a trend.
        # Require a full mean absolute deviation of the paired differences.
        # Do not let smoothing mask a predicted crossing.
        index = 0
        if len(errors) >= 4 and trend.eta_s is None:
            index = 2
            for candidate in (1, 0):
                gains = [e[index] - e[candidate] for e in errors]
                advantage = fmean(gains)
                if advantage > fmean(abs(g - advantage) for g in gains):
                    index = candidate
        series["method"] = ("trend", "hold", "smoothed")[index]
        series["prediction"] = candidates[index]
        if not pending or stamp + _HORIZON - pending[-1][0] >= 1:
            pending.append([stamp + _HORIZON, candidates, candidates[index]])
    series.update(errors=errors, pending=pending)


def _forecast(data):
    heat = data["temperature"]
    trend = _trend(heat, smooth=True)
    if heat:
        errors = heat["errors"]
        trend = replace(trend, method=heat.get("method"), projected=heat.get("prediction"),
                        verified=len(errors), mae=fmean(e[3] for e in errors) if errors else None,
                        hold_mae=fmean(e[1] for e in errors) if errors else None)
    return ThermalForecast(_trend(data["fan"]), trend, data["sensor"])


def _advance(old, sample, status, age):
    stamp = sample.timestamp
    temp = sample.temperature
    power = [status.power, sample.on_battery, sample.low_power]
    if (not old or not 0 < stamp - old["stamp"] <= age or old["power"] != power
            or old["mode"] != status.mode):
        old = {}

    def series(name, value, limit, kind, channel):
        if value is None:
            return None
        prev = old.get(name)
        points = []
        if prev and (prev["channel"], prev["limit"], prev["kind"]) == (channel, limit, kind):
            points = prev["points"][-3:]
        result = dict(points=points + [[stamp, value]], channel=channel, limit=limit, kind=kind)
        if name == "temperature":
            _calibrate(result, prev if points else {})
        return result

    target = status.target
    fan = series("fan", sample.fan_rpm, target * sample.fan_max_rpm
                 if target is not None and sample.fan_max_rpm is not None else None,
                 "policy" if target is not None else "unknown", sample.fan_max_rpm)
    heat = series("temperature", temp.celsius, temp.limit_c, temp.limit_kind, temp.sensor) if temp else None
    def observed(value):
        return "ok" if value is not None else "unavailable"
    sensors = sample.sensors or SensorStatus(
        observed(sample.fan_rpm), observed(temp), observed(sample.thermal_pressure), observed(sample.load),
        observed(sample.memory_pressure if sample.memory_pressure is not None else sample.available_memory_bytes),
        observed(sample.on_battery))
    return dict(version=1, stamp=stamp, power=power, mode=status.mode, fan=fan, temperature=heat,
                sensor=temp.sensor if temp else None, sensors=asdict(sensors))


def _anticipate(status, forecast, active, cap):
    """Latch at most one fan cut until a quieter period. Running grants are unaffected."""
    fan = forecast.fan
    if fan and fan.approaching and status.reduced_to is None:
        width = max(1, min(status.slot_limit, active or cap) - 1)
        return replace(status, slot_limit=width, reduced_to=width, cool=0, high=0,
                       reason="acoustic_forecast")
    return status


def _heat_cap(forecast, active, ceiling, performance):
    trend = forecast.temperature
    if trend is not None:
        if trend.eta_s == 0 and trend.limit_kind in ("device", "os"):
            return 1, "thermal"
        if (trend.approaching or trend.eta_s == 0) and (not performance or trend.limit_kind != "policy"):
            return max(1, min(ceiling, active or ceiling) - 1), "thermal_forecast"
    return ceiling, None
