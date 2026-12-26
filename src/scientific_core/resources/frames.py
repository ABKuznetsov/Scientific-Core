"""One owner per presentation target. No clocks, threads or device APIs run on import."""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from statistics import median
from time import monotonic

from ..lifecycle import ScopeClosed


def _duration(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Expected finite nonnegative frame timings.")


@dataclass(frozen=True, slots=True)
class FrameTiming:
    """Milliseconds. CPU covers preparation and encoding. Waits are separate observations."""
    cpu_ms: float
    gpu_ms: float | None = None
    drawable_wait_ms: float | None = None
    buffer_wait_ms: float | None = None
    display_sync_ms: float | None = None
    input_latency_ms: float | None = None
    presentation_latency_ms: float | None = None

    def __post_init__(self):
        _duration(self.cpu_ms)
        for value in (self.gpu_ms, self.drawable_wait_ms, self.buffer_wait_ms,
                      self.display_sync_ms, self.input_latency_ms, self.presentation_latency_ms):
            if value is not None:
                _duration(value)


@dataclass(frozen=True, slots=True)
class FrameRates:
    """Owner-observed rates over one measurement window, including idle time."""
    requested_fps: float
    display_max_fps: float | None
    callback_fps: float | None
    rendered_fps: float
    presented_fps: float | None
    frames_in_flight: int
    elapsed_ms: float


class FramePacer:
    """Event-driven, bounded presentation for one component. The host owns the event loop."""
    _rates = {"overlay": 60, "refine": 30, "results": 10, "progress": 5}

    def __init__(self, *, refresh_hz=60, min_fps=30, max_in_flight=3):
        for rate in (refresh_hz, min_fps):
            _duration(rate)
        if not 0 < min_fps <= refresh_hz or type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("Invalid presentation rate or queue capacity.")
        self._goal = self._requested = refresh_hz
        self._maximum, self._floor = None, min_fps
        self._minimum = min_fps
        self._limit = max_in_flight
        self._pending = {}
        self._host = self._reserve = None
        self._visible = True
        self._closed = False
        self._display = refresh_hz
        self._probe = self._confirmed = None
        self._probe_interval = .125
        self._reset()
        self._reset_rates(monotonic())

    def _reset_rates(self, now):
        self._since = now
        self._callbacks = self._presented = None
        self._rendered = 0

    def set_display(self, max_fps=None, *, max_in_flight=None):
        """Bind capabilities of the window's current output. None denotes an unknown limit."""
        self._open()
        if max_fps is not None:
            _duration(max_fps)
            if not max_fps:
                raise ValueError("Invalid display maximum.")
        if max_in_flight is not None:
            if type(max_in_flight) is not int or max_in_flight < 1:
                raise ValueError("Invalid queue capacity.")
            self._limit = max_in_flight
        mode = self._mode
        self.idle()
        self._maximum = max_fps
        self._requested = min(self._goal, max_fps) if max_fps is not None else self._goal
        self._minimum = min(self._requested, self._floor)
        self._display = self._compute = self._requested
        self._probe = self._confirmed = None
        self._probe_interval = .125
        self._reset_rates(monotonic())
        if mode is not None:
            self.request(mode)

    def callback(self, count=1):
        """Count actual display callbacks, never requested timer ticks."""
        self._open()
        if type(count) is not int or count < 0:
            raise ValueError("Invalid callback count.")
        self._callbacks = (self._callbacks or 0) + count

    def rendered(self, ticket):
        """Count a prepared submission once, independently of its eventual presentation."""
        if ticket not in self._pending:
            return False
        generation, submitted, interval = self._pending[ticket]
        if submitted or generation is not self._generation:
            return False
        self._pending[ticket] = generation, True, interval
        self._rendered += 1
        return True

    def rates(self, *, reset=False):
        """Snapshot event counts divided by elapsed owner time. Missing sources stay unknown."""
        self._open()
        now = monotonic()
        seconds = max(0., now - self._since)
        def rate(count):
            return None if count is None else count / seconds if seconds else 0.
        result = FrameRates(self._goal, self._maximum, rate(self._callbacks), rate(self._rendered),
                            rate(self._presented), self.in_flight, seconds * 1000)
        if reset:
            self._reset_rates(now)
        return result

    def _reset(self):
        self._generation = object()
        self._mode = None
        self._due = 0.
        self._dirty = False
        self._samples = deque(maxlen=7)
        self._costs = deque(maxlen=7)
        self._last = self._latest = self._admitted = None
        self._miss = False
        self._trial = self._resume = None
        self._compute = self._requested
        self._stage = None

    @property
    def motion_hz(self):
        """Current motion ceiling, independent of slower progress and refinement layers."""
        return min(self._display, self._compute)

    @property
    def display_hz(self):
        """Presentation ceiling for quality budgeting, before compute throttling."""
        return self._display

    @property
    def limit_reason(self):
        """Current motion constraint, independent of the OS or rendering backend."""
        if self._compute < self._display:
            return self._stage
        if self._display < self._requested:
            return "presentation"
        return "display" if self._requested < self._goal else None

    def _open(self):
        if self._closed:
            raise ScopeClosed("Presentation controller closed.")

    @property
    def in_flight(self):
        return len(self._pending)

    @property
    def effective_hz(self):
        """Current submission ceiling, zero when inactive."""
        if not self._visible or self._mode is None:
            return 0
        if self._mode == "motion":
            return self.motion_hz
        return min(self._display, self._rates.get(self._mode, self._display))

    @property
    def presented_hz(self):
        """Recent cadence of distinct motion presentations, excluding idle gaps."""
        return 1000 / median(s[0] for s in self._samples) if self._samples else None

    @property
    def latest(self):
        """Most recent confirmed motion measurement, without any payload."""
        return self._latest

    def _priority(self, active):
        if active and self._host is not None and self._reserve is None:
            self._reserve = self._host.interaction()
            self._reserve.__enter__()
        elif not active and self._reserve is not None:
            self._reserve.__exit__(None, None, None)
            self._reserve = None

    def request(self, mode="motion"):
        """Mark changed content. Repeated requests coalesce until begin succeeds."""
        self._open()
        if type(mode) is not str or (mode not in ("motion", "final") and mode not in self._rates):
            raise ValueError("Unknown presentation mode.")
        if self._mode != mode:
            self._reset()
            self._mode = mode
            self._priority(self._visible and mode in ("motion", "overlay"))
        self._dirty = True

    def idle(self):
        """Stop all scheduled work. Existing submissions must still be retired."""
        self._open()
        self._priority(False)
        self._reset()

    def set_visible(self, visible):
        self._open()
        if type(visible) is not bool:
            raise TypeError("Expected a visibility flag.")
        if visible != self._visible:
            mode = self._mode
            self.idle()
            self._visible = visible
            if mode is not None:
                self.request(mode)

    @property
    def delay_ms(self):
        """None means wait for input, visibility or a completion, without a timer."""
        if (not self._dirty or not self._visible or self._closed
                or len(self._pending) >= self._limit):
            return None
        remaining = self._due - monotonic()
        return 0. if remaining < 1e-8 else remaining * 1000

    def begin(self):
        """Return a single-use ticket, or None without scheduling more work."""
        self._open()
        if self.delay_ms != 0:
            return None
        now = monotonic()
        ticket = object()
        period = 1 / self.effective_hz
        # Preserve phase under small timer jitter. Never catch up a missed burst.
        due = max(self._due + period, now + period * .8) if self._due else now + period
        if self._resume is not None:
            # Keep the original phase even if the device dropped the early probe.
            if self._resume - now >= .8 / self._compute:
                due = self._resume
            self._trial, self._resume = ticket, None
        elif (self._mode == "motion" and self._probe is not None and now >= self._probe
              and self._compute > self._display):
            # Advance a single opportunity. Keep the learned budget until a faster present.
            self._resume = due
            self._probe_interval = min(2., self._probe_interval * 4)
            self._probe = now + self._probe_interval
            due = now + 1 / self._compute
        self._due = due
        self._dirty = False
        interval = None if self._admitted is None else 1000 * (now - self._admitted)
        self._admitted = now
        self._pending[ticket] = self._generation, False, interval
        return ticket

    def complete(self, ticket, timing=None, *, presented_at=None):
        """Retire a submission. Only confirmed display timestamps in seconds affect cadence."""
        if ticket not in self._pending:
            return False
        if timing is not None and type(timing) is not FrameTiming:
            raise TypeError("Expected FrameTiming.")
        if presented_at is not None:
            _duration(presented_at)
        generation, _, interval = self._pending.pop(ticket)
        if generation is not self._generation:
            return True
        if presented_at is not None:
            self._presented = self._presented or 0
            if presented_at > (self._confirmed or 0):
                self._confirmed = presented_at
                self._presented += 1
        if self._mode != "motion":
            return True
        if timing is not None:
            self._adapt_compute(timing)
        if presented_at is None:
            return True
        if not presented_at or presented_at == self._last:
            self._miss = True
            return True
        if self._last is not None and presented_at < self._last:
            return True
        previous, self._last = self._last, presented_at
        if timing is not None:
            self._latest = timing
        missed, self._miss = self._miss, False
        if previous is None:
            return True
        gap = (presented_at - previous) * 1000
        if gap > max(250., 4000/self._minimum):
            self._samples.clear()
            return True
        period = 1000 / self._display
        waiting = timing is not None and max(timing.cpu_ms, timing.gpu_ms or 0.) < .85 * gap and (
            (timing.drawable_wait_ms or 0.) > .2 * period or
            (timing.display_sync_ms or 0.) > period)
        excess = missed or (interval is not None and interval < .85 * gap)
        self._samples.append((gap, waiting or excess))
        if ticket is self._trial and gap < .85 * period:
            self._set_display_rate(min(self._requested, 1000 / gap))
        elif len(self._samples) >= 5:
            observed = median(g for g, _ in self._samples)
            if observed < .85 * period:
                self._set_display_rate(min(self._requested, 1000 / observed))
            # A brief stall or slow input must not turn into a persistent
            # display limit. The evidence must belong to the long gaps.
            elif (observed > 1.18 * period and
                  sum(evidence and duration > 1.18 * period
                      for duration, evidence in self._samples) >= 5):
                self._set_display_rate(max(self._minimum, 1000 / observed))
        return True

    def _set_display_rate(self, hz):
        if abs(hz - self._display) < .001:
            return
        self._display = self._requested if hz >= .99 * self._requested else hz
        # Probe early after a new slowdown. A sustained cap reduces probes
        # to one early opportunity every two seconds, even across gestures.
        self._probe_interval = .125
        self._probe = monotonic() + self._probe_interval if self._display < self._requested else None
        self._samples.clear()
        self._trial = self._resume = None
        self._retime()

    def _retime(self):
        self._resume = None
        if self._admitted is not None:
            self._due = self._admitted + 1 / self.motion_hz

    def _adapt_compute(self, timing):
        # Give the detail controller several frames to absorb transient load.
        self._costs.append((timing.cpu_ms, timing.gpu_ms or 0.))
        if len(self._costs) < self._costs.maxlen:
            return
        cost = median(max(c, g) for c, g in self._costs)
        capacity = self._requested if not cost else min(self._requested, 1000 / cost)
        capacity = max(self._minimum, capacity)
        if (capacity < .9 * self._compute or capacity > 1.1 * self._compute or
                capacity == self._requested and self._compute < capacity):
            self._compute = capacity
            self._stage = "gpu" if sum(g > c for c, g in self._costs) >= 4 else "cpu"
            self._retime()

    def close(self):
        if not self._closed:
            self.idle()
            self._pending.clear()
            self._host = None
            self._closed = True
