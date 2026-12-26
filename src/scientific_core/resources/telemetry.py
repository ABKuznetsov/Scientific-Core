"""Owner-sampled process readings. No sampler thread or changes to GC policy."""
import gc
import sys
from threading import RLock
from time import process_time

from .. import platform_resources
from .acoustics import _fraction
from .hardware import _probe
from .frames import FrameTiming
from .policy import Telemetry, _number, monotonic
from .guidance import Temperature, SensorStatus


def _read_sensor(reader):
    try:
        value = reader()
        return value, "ok" if value is not None else "unavailable"
    except PermissionError:
        return None, "denied"
    except NotImplementedError:
        return None, "unsupported"
    except FileNotFoundError:
        return None, "absent"
    except (TypeError, ValueError, OverflowError):
        return None, "invalid"
    except Exception:
        return None, "error"


def _temperature():
    if sys.platform == "darwin":
        from ..platform_resources._darwin import pmu_temperature
        value = pmu_temperature()
        return Temperature(value, sensor="pmu-tdie-max") if value is not None else None
    if sys.platform != "linux":
        raise NotImplementedError
    data = platform_resources._linux_temperature()
    if data:
        value, limit, sensor = data
        return Temperature(value, limit, "os" if limit is not None else "unknown", sensor)


class SystemTelemetry:
    """Machine-wide CPU busy fraction between calls. No process enumeration or GC hooks."""

    def __init__(self, *, fan_reader=None, thermal_reader=None, temperature_reader=None, pmu=False):
        if type(pmu) is not bool:
            raise TypeError("Expected a boolean PMU preference.")
        self._disabled = sys.platform == "darwin" and not pmu and temperature_reader is None
        if temperature_reader is not None and not callable(temperature_reader):
            raise TypeError("Expected a callable temperature reader.")
        self._temperature = _temperature if temperature_reader is None else temperature_reader
        if fan_reader is not None and not callable(fan_reader):
            raise TypeError("Expected a callable fan reader.")
        self._fan = platform_resources.fan_speed if fan_reader is None else fan_reader
        self._unsupported_fan = fan_reader is None and sys.platform not in ("darwin", "linux")
        if thermal_reader is not None and not callable(thermal_reader):
            raise TypeError("Expected a callable thermal reader.")
        self._heat = (platform_resources.thermal_pressure,)
        if thermal_reader is not None:
            self._heat += (thermal_reader,)
        self._previous = _probe(platform_resources.cpu_times)
        self._read = _probe(platform_resources.process_reader)

    def __call__(self):
        now = monotonic()
        counters, cpu_status = _read_sensor(platform_resources.cpu_times)
        old, self._previous = self._previous, counters
        busy = None
        if old is not None and counters is not None:
            elapsed, idle = counters[0] - old[0], counters[1] - old[1]
            if elapsed > 0 and 0 <= idle <= elapsed:
                busy = 1 - idle / elapsed
        fields = (_probe(lambda: self._read(now)) if self._read else None) or {}
        def fan():
            if self._unsupported_fan:
                raise NotImplementedError
            reading = self._fan()
            if reading is not None:
                rpm, maximum = reading
                if _fraction(rpm, maximum) is None:
                    raise ValueError
                return rpm, maximum

        reading, fan_status = _read_sensor(fan)
        rpm, maximum = reading or (None, None)
        temperature, temp_status = (None, "disabled") if self._disabled else _read_sensor(self._temperature)
        if temperature is not None and type(temperature) is not Temperature:
            temperature, temp_status = None, "invalid"
        thermal = fields.get("thermal_pressure")
        heat_status = "unavailable"
        for read in self._heat:
            extra, code = _read_sensor(read)
            if type(extra) in (float, int) and 0 <= extra <= 1:
                thermal = max(thermal or 0., extra)
            elif code != "unavailable":
                heat_status = "invalid" if code == "ok" else code
        memory, memory_status = _read_sensor(platform_resources.system_memory_pressure)
        available, available_status = _read_sensor(platform_resources.available_memory)
        battery, power_status = _read_sensor(platform_resources.on_battery)
        sensors = SensorStatus(fan_status, temp_status, "ok" if thermal is not None else heat_status,
                               "warming" if busy is None and counters is not None else cpu_status,
                               available_status if memory_status == "unavailable" else memory_status,
                               power_status)
        return Telemetry(timestamp=now, load=busy, available_slots=_probe(platform_resources.usable_cores),
                         fan_rpm=rpm, fan_max_rpm=maximum, temperature=temperature, sensors=sensors,
                         memory_pressure=memory, available_memory_bytes=available,
                         thermal_pressure=thermal, low_power=fields.get("low_power"),
                         on_battery=battery)


class LocalTelemetry:
    """One explicit sampling window for a host, including the current interpreter's GC."""

    def __init__(self):
        self._active = False
        self._lock = RLock()
        self._callback = None
        self.latest = None

    def __enter__(self):
        if self._active:
            raise RuntimeError("Telemetry is already active.")
        try:
            self._read = _probe(platform_resources.process_reader)
        except ImportError:
            self._read = None
        self._last = monotonic()
        self._cpu = process_time()
        if self._read is not None:
            _probe(lambda: self._read(self._last))
        self._started = None
        self._total = self._peak = 0.
        self._latency = self._frame = self.latest = None
        self._active = True
        self._callback = self._collection
        gc.callbacks.append(self._callback)
        return self

    def __exit__(self, *_):
        with self._lock:
            self._active = False
            if self._callback is not None and self._callback in gc.callbacks:
                gc.callbacks.remove(self._callback)
            self._callback = None
            self._read = None

    def _collection(self, phase, info):
        # A collection may run on any thread. Keep constant space, no host
        # callbacks, logging, object retention or scheduler lock in this path.
        now = monotonic()
        with self._lock:
            if not self._active:
                return
            if phase == "start":
                self._started = now
            elif phase == "stop" and self._started is not None:
                duration = max(0., now - self._started)
                self._started = None
                self._peak = max(duration, self._peak)
                self._total += duration

    def record_frame(self, interval_ms):
        """Record one split frame, or a legacy continuous delivery gap."""
        if not self._active:
            raise RuntimeError("Use LocalTelemetry inside a with block.")
        if type(interval_ms) is FrameTiming:
            if self._frame is None or interval_ms.cpu_ms >= self._frame.cpu_ms:
                self._frame = interval_ms
            return
        _number(interval_ms)
        self._latency = max(self._latency or 0., interval_ms)

    def __call__(self):
        if not self._active:
            raise RuntimeError("Use LocalTelemetry inside a with block.")
        with self._lock:
            now = monotonic()
            peak, total = self._peak, self._total
            self._peak = self._total = 0.
        cpu = process_time()
        elapsed = now - self._last
        fields = _probe(lambda: self._read(now)) if self._read is not None else None
        fields = fields or {}
        if elapsed > 0:
            fields.setdefault("cpu_cores", max(0., cpu - self._cpu) / elapsed)
            fields["gc_fraction"] = min(1., total / elapsed)
        self._last, self._cpu = now, cpu
        latency, self._latency = self._latency, None
        frame, self._frame = self._frame, None
        self.latest = Telemetry(timestamp=now, latency_ms=latency, frame=frame, gc_pause_ms=peak * 1000,
                                available_slots=_probe(platform_resources.usable_cores),
                                memory_pressure=_probe(platform_resources.memory_pressure), **fields)
        return self.latest
