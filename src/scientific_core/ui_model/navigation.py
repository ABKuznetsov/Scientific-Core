"""Single-owner sampling and pacing for continuous navigation."""
from dataclasses import dataclass, replace
from math import ceil, isfinite
from threading import Lock
from time import monotonic, perf_counter, thread_time
from weakref import ref

from ..lifecycle import ScopeClosed
from ..resources import FramePacer, FrameTiming, ResourceGroup
from ..tasks import LatestPreview
from .plots import PlotFrame, PlotModel, PlotViewport
from .scene import SceneFrame, SceneView


@dataclass(frozen=True, slots=True, weakref_slot=True)
class NavigationResult:
    """A motion frame describes its own viewport. Only the latest target can settle."""
    request_id: int
    latest_id: int
    frame: PlotFrame | SceneFrame | None
    error: str | None
    final: bool
    prepare_ms: float | None
    interval_ms: float | None = None
    view: PlotViewport | SceneView | None = None
    slots: int = 1
    target_ms: float | None = None
    cpu_ms: float | None = None


class _Progress:
    """One replaceable, self-contained display sample per running refinement."""

    def __init__(self):
        self._lock = Lock()
        self._sample = None

    def publish(self, frame, elapsed):
        with self._lock:
            self._sample = frame, elapsed

    def take(self):
        with self._lock:
            sample, self._sample = self._sample, None
            return sample


@dataclass(frozen=True, slots=True)
class _Timing:
    period_ms: float
    deadline_ms: float
    target_ms: float

    def response(self, sample, render_ms):
        if type(render_ms) is FrameTiming:
            # CPU and GPU can overlap. GC reduces only the CPU allowance.
            gpu = render_ms.gpu_ms or 0
            if max(render_ms.cpu_ms, gpu) > self.deadline_ms:
                return .5
            load = max(render_ms.cpu_ms/self.target_ms, gpu/(.8 * self.period_ms))
            if load > 1:
                return max(.5, .9 / load)
            return 1.25 if load < .7 else 1
        elapsed = sample.prepare_ms + render_ms
        # Delivery gaps already include scheduling and may include drawing. Never add them twice.
        interval = sample.interval_ms or 0
        if max(elapsed, interval) > self.deadline_ms:
            return .5
        elif elapsed > self.target_ms:
            return max(.5, .9 * self.target_ms / elapsed)
        elif interval > 1.5 * self.period_ms:
            return .75
        return 1.25 if elapsed < .7 * self.target_ms else 1


@dataclass(frozen=True, slots=True)
class _Target:
    number: int
    view: PlotViewport | SceneView


@dataclass(frozen=True, slots=True)
class _Detail:
    columns: int
    fast: int = 0
    over_budget: bool = False

    def adjust(self, sample, timing, render_ms=0):
        # A previous sample may already have launched a worker with a different limit.
        pixels = sample.frame.window.pixels
        factor = timing.response(sample, render_ms)
        if factor < 1:
            # One moderately expensive frame need not discard good geometry.
            # A missed minimum frame rate still requires immediate relief.
            if (type(render_ms) is FrameTiming and not self.over_budget
                    and max(render_ms.cpu_ms, render_ms.gpu_ms or 0.) <= timing.deadline_ms):
                return _Detail(self.columns, over_budget=True)
            return _Detail(min(self.columns, max(1, int(pixels * factor))))
        if factor > 1:
            if self.fast >= 2:
                return _Detail(ceil(pixels * factor))
            return _Detail(self.columns, self.fast + 1)
        return _Detail(self.columns)


def _geometry(view):
    if isinstance(view, SceneView):
        return view.selected
    return view.width, view.height, view.pixel_ratio, view.y_range


class _Navigation:
    def __init__(self, *, current, resource_group, memory_bytes, target_ms, settle_ms,
                 refresh_hz, min_fps):
        if current is not None and not callable(current):
            raise TypeError("Expected a current revision and access predicate.")
        if resource_group is not None and not isinstance(resource_group, ResourceGroup):
            raise TypeError("Expected a ResourceGroup.")
        if (type(settle_ms) not in (int, float) or not isfinite(settle_ms) or settle_ms < 0
                or any(type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
                       for rate in (refresh_hz, min_fps)) or min_fps > refresh_hz):
            raise ValueError("Invalid navigation timing.")
        self._automatic = target_ms == "auto"
        if self._automatic:
            target_ms = 800 / refresh_hz  # Reserve 20% of a display interval for the host.
        if target_ms is not None and (type(target_ms) not in (int, float)
                                      or not isfinite(target_ms) or target_ms <= 0):
            raise ValueError("Invalid navigation target.")
        if (type(memory_bytes) is not int
                or memory_bytes < 0 or memory_bytes and
                (resource_group is None or memory_bytes > resource_group.limits.memory_bytes)):
            raise ValueError("Invalid navigation allowance.")
        self._current, self._memory = current, memory_bytes
        self._delay = settle_ms / 1000
        self._timing = None if target_ms is None else _Timing(
            1000 / refresh_hz, 1000 / min_fps, min(target_ms, 800 / refresh_hz))
        self._last_delivery = None
        self._group = resource_group
        self._queue = LatestPreview() if resource_group is None else resource_group.preview()
        factory = FramePacer if resource_group is None else self._queue._group.frame_pacer
        self.pacer = factory(refresh_hz=refresh_hz, min_fps=min_fps)
        self._latest = self._active = None
        self._sequence = self._shown = 0
        self._deadline = 0.0
        self._feedback = None
        self._progress = None
        self._checking = False

    @property
    def busy(self):
        """Includes the quiet interval before the final frame."""
        return not self._queue.closed and (self._latest is not None or self._queue.busy)

    def _open(self):
        if self._queue.closed:
            raise ScopeClosed("Navigation is closed.")
        if self._checking:
            raise RuntimeError("Cannot drive navigation from its current predicate.")

    def request(self, viewport):
        """Keep the newest position. A running motion sample can finish in its own coordinates."""
        self._open()
        self._check_view(viewport)
        if self._latest is not None and self._latest.view == viewport:
            return self._latest.number
        if self._latest is not None and _geometry(self._latest.view) != _geometry(viewport):
            self._feedback = None
        if self._active is not None:
            target, final, _ = self._active
            if final or self._queue.waiting or _geometry(target.view) != _geometry(viewport):
                self._discard_active()
        self._sequence += 1
        self._latest = _Target(self._sequence, viewport)
        self._deadline = monotonic() + self._delay
        return self._sequence

    def settle(self):
        """The host observed gesture end. Skip any remaining quiet interval."""
        self._open()
        self._deadline = float("-inf")

    def _source_current(self):
        return True

    def _allowed(self):
        if not self._source_current():
            self.cancel()
            return False
        if self._current is None:
            return True
        self._checking = True
        try:
            valid = bool(self._current()) and self._source_current()
        except BaseException:
            self.cancel()
            raise
        finally:
            self._checking = False
        if not valid:
            self.cancel()
        return valid and not self._queue.closed and self._latest is not None

    def report_render(self, sample, render_ms):
        """Supply total split costs or legacy incremental render time for the last motion sample."""
        self._open()
        if type(render_ms) is not FrameTiming and (
                type(render_ms) not in (int, float) or not isfinite(render_ms) or render_ms < 0):
            raise ValueError("Expected a finite nonnegative render duration.")
        if (type(sample) is not NavigationResult or self._feedback is None
                or self._feedback[0]() is not sample):
            return False
        # Recompute the same observation instead of counting a second fast or slow frame.
        _, before, timing = self._feedback
        self._feedback = None
        if type(render_ms) is FrameTiming and render_ms.gpu_ms is None and self.pacer.latest is not None:
            render_ms = replace(render_ms, gpu_ms=self.pacer.latest.gpu_ms)
        self._detail = before.adjust(sample, timing, render_ms)
        return True

    def _start(self, target, final):
        prepare, width = self._prepare(target.view, final)
        timing = None if final else self._timing
        # A compute bottleneck should not buy more detail and amplify itself.
        if timing is not None and self._automatic and self.pacer.display_hz < 1000 / timing.period_ms:
            period = 1000 / self.pacer.display_hz
            timing = replace(timing, period_ms=period, target_ms=.8 * period,
                             deadline_ms=max(period, timing.deadline_ms))
        if timing is not None and self._group is not None:
            budget = self._group.frame_budget_ms(timing.target_ms)
            if budget != timing.target_ms:
                timing = replace(timing, target_ms=budget)

        def timed(ctx):
            start = perf_counter()
            cpu = thread_time()
            frame = prepare(ctx)
            return frame, (perf_counter() - start) * 1000, ctx.slots, (thread_time()-cpu)*1000

        self._queue.request(timed, memory_bytes=self._memory, max_slots=width)
        self._active = target, final, timing
        self._queue.poll()

    def poll(self):
        """Collect at most one sample and start the newest waiting position without blocking."""
        self._open()
        if self._latest is not None:
            self._allowed()  # A denial cancels the request. Still drain its worker below.
        if self._queue.closed:
            return None
        if (self._active is not None and not self._active[1] and self._queue.waiting
                and monotonic() >= self._deadline):
            # The gesture ended before admission. Only the screen frame is needed.
            self._discard_active()
        result = None
        if self._queue.busy:
            reply = self._queue.poll()
            if self._queue.busy:
                if self._progress is not None and (sample := self._progress.take()) is not None:
                    target = self._active[0]
                    if self._latest is target and self._allowed():
                        frame, elapsed = sample
                        return NavigationResult(target.number, target.number, frame, None, False,
                                                elapsed, view=target.view)
                return None
            self._progress = None
            active, self._active = self._active, None
            if active is not None and reply is not None:
                if not self._allowed():
                    return None
                target, final, timing = active
                latest = self._latest.number
                self._feedback = None
                previous, self._last_delivery = self._last_delivery, None
                if reply.error is not None:
                    if target.number == latest:
                        self.pacer.idle()
                        self._latest = None
                        return NavigationResult(latest, latest, None, reply.error, True, None, view=target.view)
                else:
                    frame, elapsed, slots, cpu = reply.value
                    now = monotonic()
                    interval = None if final or previous is None else (now - previous) * 1000
                    result = NavigationResult(target.number, latest, frame, None, final, elapsed, interval,
                                              target.view, slots, timing.target_ms if timing else None, cpu)
                    if final:
                        self._latest = None
                        return result
                    # Measure cadence only with back-to-back work. Idle input is not a slow frame.
                    if target.number != latest and now < self._deadline:
                        self._last_delivery = now
                    self._shown = target.number
                    if timing is not None:
                        self._feedback = ref(result), self._detail, timing
                        self._detail = self._detail.adjust(result, timing)
        if self._latest is not None and self._active is None:
            final = monotonic() >= self._deadline
            if final or self._shown != self._latest.number:
                if final:
                    self.pacer.idle()
                self._start(self._latest, final)
        return result

    def _discard_active(self):
        self._active = self._last_delivery = self._progress = None
        self._queue.cancel()

    def cancel(self):
        """Discard the gesture and its replies. Poll until the worker releases its grant."""
        self._latest = self._feedback = None
        if not self._queue.closed:
            self.pacer.idle()
        self._discard_active()

    def close(self):
        self._queue.close()
        self.pacer.close()
        self._latest = self._active = self._current = None
        self._group = self._feedback = self._progress = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc):
        self.close()


class PlotNavigation(_Navigation):
    """One stable plot and channel selection, one worker and one replaceable target."""

    def __init__(self, plot, *, channels=None, current=None, resource_group=None,
                 memory_bytes=0, max_points=1_000_000, target_ms="auto", settle_ms=80,
                 initial_columns=1200, refresh_hz=60, min_fps=30, refine_batch=0, priority=(),
                 refine_ms="auto"):
        if type(plot) is not PlotModel:
            raise TypeError("Expected a PlotModel.")
        if plot.series is None:
            raise ScopeClosed("Plot is closed.")
        if type(initial_columns) is not int or initial_columns < 1:
            raise ValueError("Expected a positive starting column budget.")
        if type(max_points) is not int or max_points < 0:
            raise ValueError("Invalid point limit.")
        names = plot.series.channels if channels is None else tuple(channels)
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected distinct visible channels.")
        for name in names:
            plot.series.values(name)
        priority = tuple(priority)
        preferred = set(priority)
        if (type(refine_batch) is not int or refine_batch < 0 or len(preferred) != len(priority)
                or not preferred.issubset(names) or (priority and not refine_batch)):
            raise ValueError("Expected a nonnegative batch size and distinct selected priority channels.")
        self._order = priority + tuple(name for name in names if name not in preferred)
        if refine_ms != "auto" and refine_ms is not None and (
                type(refine_ms) not in (int, float) or not isfinite(refine_ms) or refine_ms <= 0):
            raise ValueError("Expected a positive refinement budget, 'auto' or None.")
        self._priority_count = len(priority)
        self._refine_ms = refine_ms
        self._batch = refine_batch
        self._delivered = None
        self._plot, self._names, self._max_points = plot, names, max_points
        self._initial = max(1, initial_columns // len(names))
        self._detail = _Detail(self._initial)
        super().__init__(current=current, resource_group=resource_group, memory_bytes=memory_bytes,
                         target_ms=target_ms, settle_ms=settle_ms, refresh_hz=refresh_hz, min_fps=min_fps)

    def _source_current(self):
        series = self._plot.series if self._plot is not None else None
        if series is None or not series._times:
            return False
        if series._stream is not None:
            try:
                series._stream._check()
            except ScopeClosed:
                return False
        return True

    def _check_view(self, view):
        if not self._source_current():
            raise ScopeClosed("Plot is closed.")
        if type(view) is not PlotViewport:
            raise TypeError("Expected a PlotViewport.")

    def _motion_columns(self, view):
        limit = self._plot.motion_columns
        if self._timing is None:
            return limit
        count = len(self._names)
        base = min(self._initial, view.width / self._plot.motion_stride * view.pixel_ratio)
        if limit:
            base = min(base, limit // count)
        # A fixed renderer cost can exceed the target at every resolution.
        # Retain at least an eighth of the starting detail in that case.
        floor = max(1, int(base // 8))
        if self._detail.columns < floor:
            self._detail = _Detail(floor)
        if self._group is not None and self._group.pressure:
            # Use a fixed ceiling during sustained pressure, without halving on every tick.
            self._detail = _Detail(min(self._detail.columns, max(1, int(base // 2))))
        adaptive = self._detail.columns * count
        return min(limit, adaptive) if limit else adaptive

    def _prepare(self, view, final):
        plot, names, limit = self._plot, self._names, self._max_points
        batch, order = self._batch, self._order
        progress = _Progress() if final and batch and len(names) > 1 else None
        self._progress = progress
        columns = plot.motion_columns if final and progress is None else self._motion_columns(view)
        group, priority = self._group, self._priority_count
        target = self._refine_ms
        if target == "auto":
            target = 800 / self.pacer.display_hz
            if self._timing is not None and not self._automatic:
                target = min(target, self._timing.target_ms)

        def budget():
            if target is None or group is None:
                return target
            available = group.frame_budget_ms(target)
            return available / 2 if group.pressure else available

        def prepare(ctx):
            if progress is not None:
                start = perf_counter()

                def publish(frame):
                    ctx.checkpoint()
                    progress.publish(frame, (perf_counter() - start) * 1000)

                return plot._frame(view, channels=names, moving=False, full=False,
                                   max_points=limit, columns=columns,
                                   refinement=(order, batch, publish, budget, priority))
            return plot._frame(view, channels=names, moving=not final, full=False,
                               max_points=limit, columns=columns)

        return prepare, 1

    def poll(self):
        """Return at most one sample, coalescing any unread intermediate refinements."""
        reply = super().poll()
        if reply is not None:
            self._delivered = ref(reply) if reply.frame is not None else None
        return reply

    def _accepts(self, sample):
        return (not self._queue.closed and self._delivered is not None and self._delivered() is sample
                and sample.latest_id == self._sequence)

    def cancel(self):
        self._delivered = None
        super().cancel()

    def close(self):
        super().close()
        self._plot = self._delivered = None
