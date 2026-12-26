"""Shared observations of sustained demand. Never start work to calibrate a machine."""
from dataclasses import asdict, dataclass
from math import floor, isfinite

from .guidance import Temperature


_WINDOW = 30.
_LIFETIME = 86400.
_PROFILES = 12
_POINTS = 16


@dataclass(frozen=True, slots=True)
class ThermalResponse:
    """Rolling moments for a thirty-second change conditioned on the starting level."""
    start: float
    change: float
    variance: float
    covariance: float

    def __post_init__(self):
        if not all(_finite(v) for v in (self.start, self.change, self.variance, self.covariance)) or self.variance < 0:
            raise ValueError("Invalid thermal response.")

    def project(self, value):
        """A first-order response cannot amplify a difference in starting level."""
        if not _finite(value):
            raise ValueError("Invalid starting level.")
        coefficient = min(0., max(-1., self.covariance / self.variance)) if self.variance else 0.
        return value + self.change + coefficient * (value - self.start)


@dataclass(frozen=True, slots=True)
class ThermalPoint:
    """One demand bucket in CPU slots, including estimated external occupancy."""
    demand_slots: int
    windows: int
    hot_windows: int
    strikes: int
    last_observed: float
    fan: ThermalResponse | None
    temperature: ThermalResponse | None


@dataclass(frozen=True, slots=True)
class ThermalProfile:
    on_battery: bool | None
    low_power: bool | None
    cpu_slots: int
    fan_max_rpm: float | None
    sensor: str | None
    limit_c: float | None
    limit_kind: str
    thermal_signal: bool
    mode: str
    target: float
    hysteresis: float
    cooling_s: float | None
    points: tuple[ThermalPoint, ...]


@dataclass(frozen=True, slots=True)
class SustainedLoad:
    """Soft total admission target for this computer. Existing grants are unchanged."""
    power: str
    background_slots: int
    slot_limit: int | None
    reason: str
    demand_slots: int | None
    windows: int
    fan_rpm_30s: float | None
    temperature_c_30s: float | None
    cooling_s: float | None
    cool_remaining_s: float | None
    window_s: float


def _point(raw):
    data = dict(raw)
    for key in ("fan", "temperature"):
        if data[key] is not None:
            data[key] = ThermalResponse(**data[key])
    return ThermalPoint(**data)


def _profiles(model):
    return tuple(ThermalProfile(**row["config"], cooling_s=row["cooling"],
                                points=tuple(_point(p) for p in row["points"]))
                 for row in model["profiles"])


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


def _validate_config(config):
    if (type(config["cpu_slots"]) is not int or config["cpu_slots"] < 1
            or config["mode"] not in ("balanced", "quiet")
            or type(config["thermal_signal"]) is not bool
            or any(v is not None and type(v) is not bool for v in (config["on_battery"], config["low_power"]))
            or not 0 < config["hysteresis"] < config["target"] <= 1):
        raise ValueError("Invalid thermal configuration.")
    maximum = config["fan_max_rpm"]
    if maximum is not None and (not _finite(maximum) or maximum <= 0):
        raise ValueError("Invalid fan reference.")
    if config["sensor"] is not None:
        Temperature(0, config["limit_c"], config["limit_kind"], config["sensor"])
    elif config["limit_c"] is not None or config["limit_kind"] != "unknown":
        raise ValueError("Threshold without sensor.")


def _validate_live(live):
    _validate_config(live["config"])
    if (not _finite(live["cool"]) or not 0 <= live["cool"] <= _LIFETIME or not _finite(live["extra"])
            or type(live["slots"]) is not int or live["slots"] < 0):
        raise ValueError("Invalid thermal sampling state.")
    if "retreat" in live:
        slots, stamp = live["retreat"]
        if type(slots) is not int or slots < 0 or not _finite(stamp) or stamp > live["stamp"]:
            raise ValueError("Invalid cooldown.")
    if "window" in live:
        w = live["window"]
        if (w["slots"] != live["slots"] or not _finite(w["start"]) or w["start"] > live["stamp"]
                or not all(_finite(w[k]) and w[k] >= 0 for k in ("extra", "hot_s", "cool_s"))
                or not all(type(w[k]) is int and w[k] >= 0 for k in ("count", "hot_count"))
                or _finite(w["fan"]) != (live["config"]["fan_max_rpm"] is not None)
                or _finite(w["temperature"]) != (live["config"]["sensor"] is not None)):
            raise ValueError("Invalid thermal sampling window.")


def _restore_model(state, now):
    """Validate all evidence as one unit. Previous clients may advance the sample."""
    model = state.get("sustained_model")
    if model is None:
        return
    if type(model) is not dict or model.get("version") != 1:
        raise ValueError("Invalid thermal model format.")
    if type(model["profiles"]) is not list or len(model["profiles"]) > _PROFILES:
        raise ValueError("Invalid thermal profiles.")
    configs = []
    for row in model["profiles"]:
        config, points = row["config"], row["points"]
        _validate_config(config)
        if (config in configs or type(points) is not list or not 1 <= len(points) <= _POINTS
                or len({p["demand_slots"] for p in points}) != len(points)
                or row["cooling"] is not None and not 0 <= row["cooling"] <= _LIFETIME):
            raise ValueError("Invalid thermal profile.")
        configs.append(config)
    for profile in _profiles(model):
        for p in profile.points:
            if (not all(type(n) is int for n in (p.demand_slots, p.windows, p.hot_windows, p.strikes))
                    or p.demand_slots < 1 or not 0 <= p.hot_windows <= p.windows or not p.windows
                    or not 0 <= p.strikes <= min(2, p.hot_windows)
                    or not _finite(p.last_observed)
                    or (p.fan is None) != (profile.fan_max_rpm is None)
                    or (p.temperature is None) != (profile.sensor is None)):
                raise ValueError("Invalid thermal observations.")
    for row in model["profiles"]:
        row["points"] = [p for p in row["points"] if 0 <= now - p["last_observed"] <= _LIFETIME]
    model["profiles"] = [r for r in model["profiles"] if r["points"]]
    live = model.get("live")
    if live is not None and (live["stamp"] != state["stamp"] or not state.get("guidance")):
        model.pop("live")
    elif live is not None:
        _validate_live(live)
        snapshot = SustainedLoad(**live["decision"])
        if snapshot.slot_limit is not None and (type(snapshot.slot_limit) is not int or snapshot.slot_limit < 1):
            raise ValueError("Invalid thermal target.")


def _status(state):
    live = state.get("sustained_model", {}).get("live")
    return SustainedLoad(**live["decision"]) if live else None


def _limit(state, minimum):
    """Keep the original hard ceiling and the narrowest permissible choice."""
    current = _status(state)
    if current and current.slot_limit is not None:
        return min(state["cap"], max(minimum, current.slot_limit))
    return state["cap"]


def _blend(old, value):
    return value if old is None else old * .5 + value * .5


def _response(old, start, end, duration, count):
    if start is None:
        return None
    change = (end - start) * (_WINDOW / duration)
    if old is None:
        return ThermalResponse(start, change, 0., 0.)
    # Equal weight while bootstrapping, then let newer windows replace older evidence.
    weight = 1. / min(count, 4)
    dx, dy = start - old["start"], change - old["change"]
    return ThermalResponse(old["start"] + weight * dx, old["change"] + weight * dy,
                           (1 - weight) * (old["variance"] + weight * dx * dx),
                           (1 - weight) * (old["covariance"] + weight * dx * dy))


def _train(row, window, stamp, rpm, temperature):
    duration = stamp - window["start"]
    demand = window["slots"] + floor(window["extra"] / duration + .5)
    points = row["points"]
    previous = next((p for p in points if p["demand_slots"] == demand), None)
    if previous:
        points.remove(previous)
    old = previous or {}
    hot = window["hot_s"] >= duration / 2 and window["hot_count"] >= 3
    cool = window["cool_s"] >= duration * .8
    strikes = max(0, min(2, old.get("strikes", 0) + int(hot) - int(cool)))
    count = old.get("windows", 0) + 1
    point = ThermalPoint(demand, count, old.get("hot_windows", 0) + int(hot), strikes, stamp,
                         _response(old.get("fan"), window["fan"], rpm, duration, count),
                         _response(old.get("temperature"), window["temperature"], temperature, duration, count))
    points.append(asdict(point))
    del points[:-_POINTS]


def _projection(point, sample):
    rpm = degrees = None
    if point.fan is not None:
        # A reference speed is not an absolute maximum. Preserve real overshoot.
        upper = max(sample.fan_rpm, sample.fan_max_rpm)
        rpm = min(upper, max(0., point.fan.project(sample.fan_rpm)))
    if point.temperature is not None:
        degrees = point.temperature.project(sample.temperature.celsius)
    return rpm, degrees


def _decision(row, live, sample, status, extra, elapsed):
    cooling = row["cooling"]
    cool_goal = max(120., 2 * (cooling or 0.)) * (2 if sample.on_battery or sample.low_power else 1)
    points = sorted(row["points"], key=lambda p: p["demand_slots"])
    rpm = sample.fan_rpm
    temp = sample.temperature
    limit = reason = remaining = selected = estimated_rpm = estimated_c = None
    for p in points:
        if p["windows"] < 2:
            continue
        selected = p
        estimated_rpm, estimated_c = _projection(_point(p), sample)
        fan_risk = (rpm is not None and rpm < status.target * sample.fan_max_rpm <= estimated_rpm)
        heat_risk = (temp is not None and temp.limit_c is not None
                     and temp.celsius < temp.limit_c <= estimated_c)
        if p["strikes"] < 2 and not fan_risk and not heat_risk:
            continue
        limit = max(1, p["demand_slots"] - 1 - extra)
        remaining = max(0., cool_goal - live["cool"])
        reason = "sustained_background" if extra else "sustained_heat"
        if fan_risk or heat_risk:
            reason = "sustained_forecast"
        if not remaining and not heat_risk:
            limit = max(1, p["demand_slots"] - extra)
            reason = "sustained_probe"
        break
    return SustainedLoad(status.power, extra, limit, reason or ("observed" if selected else "learning"),
                         selected["demand_slots"] if selected else None, selected["windows"] if selected else 0,
                         estimated_rpm, estimated_c, cooling, remaining, elapsed)


def _observe_load(state, sample, status, budget, active, width, age):
    """Called exactly once per accepted shared sample under the machine gate."""
    model = state.get("sustained_model")
    temp = sample.temperature
    if (status.target is None or sample.load is None
            or sample.fan_rpm is None and temp is None and sample.thermal_pressure is None):
        if model:
            model.pop("live", None)
        return
    config = dict(on_battery=sample.on_battery, low_power=sample.low_power, cpu_slots=width,
                  fan_max_rpm=sample.fan_max_rpm, sensor=temp.sensor if temp else None,
                  limit_c=temp.limit_c if temp else None, limit_kind=temp.limit_kind if temp else "unknown",
                  thermal_signal=sample.thermal_pressure is not None, mode=budget.mode,
                  target=budget.base_target, hysteresis=budget.hysteresis)
    model = state.setdefault("sustained_model", dict(version=1, profiles=[]))
    rows = model["profiles"]
    row = next((item for item in rows if item["config"] == config), None)
    if row is None:
        row = dict(config=config, cooling=None, points=[])
    stamp = sample.timestamp
    busy = width * sample.load
    background = max(0., busy - active)
    live = model.get("live")
    if not live or live["config"] != config or not 0 < stamp - live["stamp"] <= age:
        live = dict(config=config, stamp=stamp, cool=0., extra=0., slots=active)
        model["live"] = live
    dt = stamp - live["stamp"]
    # Busy time includes Core. A slot grant is an upper bound on the CPU it consumed.
    # Require two readings before charging a new background load to demand.
    extra = floor(min(background, live["extra"]) + .5)
    rpm = sample.fan_rpm
    degrees = temp.celsius if temp else None
    pressure = sample.thermal_pressure or 0.
    hot = (pressure >= .5 or sample.throttled or
           rpm is not None and status.fan_fraction >= status.target or
           temp is not None and temp.limit_c is not None and degrees >= temp.limit_c)
    cool = (not hot and pressure < .4 and (rpm is None or status.fan_fraction <= status.target - budget.hysteresis)
            and (temp is None or temp.limit_c is None or degrees < temp.limit_c))
    valid = (sample.memory_pressure or 0.) < .85 and (sample.io_pressure or 0.) < .85
    if not valid:
        live.pop("retreat", None)
    elif hot:
        # Keep the last hot sample at the original width while a smaller
        # workload is still shedding its residual heat.
        if "retreat" not in live or active >= live["retreat"][0]:
            live["retreat"] = [active, stamp]
    elif cool and (retreat := live.pop("retreat", None)) and active < retreat[0] and row["points"]:
        row["cooling"] = _blend(row["cooling"], min(_LIFETIME, stamp - retreat[1]))
    live["cool"] = min(_LIFETIME, live["cool"] + dt) if valid and cool else 0.
    window = live.get("window")
    if not valid or not active or busy < active * .5 or active != live["slots"]:
        window = None
        live.pop("window", None)
    if window:
        window["count"] += 1
        window["extra"] += dt * background
        if hot:
            window["hot_s"] += dt
            window["hot_count"] += 1
        # A cooperative worker can run below its grant. Its cool window must
        # not certify the full width unless machine demand also supports it.
        if cool and busy >= active * .9:
            window["cool_s"] += dt
        if stamp - window["start"] >= _WINDOW and window["count"] >= 5:
            _train(row, window, stamp, rpm, degrees)
            if row in rows:
                rows.remove(row)
            rows.append(row)
            del rows[:-_PROFILES]
            window = None
    if window is None and valid and active and busy >= active * .5:
        window = dict(start=stamp, slots=active, extra=0., count=1, fan=rpm,
                      temperature=degrees, hot_s=0., hot_count=0, cool_s=0.)
        live["window"] = window
    live.update(stamp=stamp, slots=active, extra=background)
    live["decision"] = asdict(_decision(row, live, sample, status, extra,
                                        stamp - window["start"] if window else 0.))
