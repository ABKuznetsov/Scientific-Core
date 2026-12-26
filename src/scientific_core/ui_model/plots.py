"""Logical plot components, projection, picking and independent overlays."""
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import ceil, floor, isfinite, log10
from time import perf_counter
from weakref import ref
from types import MappingProxyType

from ..data import SeriesWindow, TimeSeries
from ..data.series import _check, _number, _lerp, _fraction
from ..lifecycle import ScopeClosed
from .descriptors import ComponentDescriptor, ComponentPort, PropertySpec


def _ports(data, selection):
    ports = (ComponentPort("data", "data", data),)
    if selection is not None:
        ports += (ComponentPort("selection", "state", selection, required=False),)
    return ports


def plot_component(data, selection=None):
    """The host binds a schema, a renderer and optionally a shared selection."""
    return ComponentDescriptor("core.plot", 1, description="Two-dimensional series",
        properties=(PropertySpec("scale", "str", "linear", choices=("linear", "log")),
                    PropertySpec("mode", "str", "line", choices=("line", "points", "step")),
                    PropertySpec("motion_stride", "int", 3, minimum=1, maximum=64),
                    PropertySpec("motion_columns", "int", 0, minimum=0),
                    PropertySpec("grid", "bool", True)),
        inputs=_ports(data, selection),
        events=(ComponentPort("picked", "event"), ComponentPort("interval", "event")))


def _ordered(a, b):
    return _number(a) and _number(b) and a < b


def _visible_range(curve, view, mode, log):
    values = list(curve.bounds or ())
    # Only the outer pairs can straddle the viewport. Never bridge a gap.
    points = curve.points
    if mode != "points" and len(points) > 1:
        for edge, left, right in ((view.start, points[0], points[1]), (view.end, points[-2], points[-1])):
            if left is None or right is None or not left[0] < edge < right[0]:
                continue
            a, b = left[1], right[1]
            fraction = _fraction(edge, left[0], right[0])
            if mode == "step":
                values.append(a)
            elif log:
                values.append(_log_value(_lerp(log10(a), log10(b), fraction)))
            else:
                values.append(_lerp(a, b, fraction))
    return (min(values), max(values)) if values else None


def _log_value(value):
    from sys import float_info
    return float_info.max if value >= log10(float_info.max) else 10.0 ** value


@dataclass(frozen=True, slots=True)
class PlotViewport:
    start: int | float
    end: int | float
    width: int | float
    height: int | float
    pixel_ratio: float = 1
    y_range: tuple | None = None

    def __post_init__(self):
        if not _ordered(self.start, self.end) or not all(
                _number(n) and n > 0 for n in (self.width, self.height, self.pixel_ratio)):
            raise ValueError("Invalid viewport bounds, size or display ratio.")
        if self.y_range is not None and (type(self.y_range) is not tuple or len(self.y_range) != 2
                                         or not _ordered(*self.y_range)):
            raise ValueError("Invalid vertical limits.")

    def x(self, time):
        return _fraction(time, self.start, self.end) * self.width

    def _shift(self, delta):
        # Preserve integer time units when a large epoch would lose low bits.
        if type(self.start) is int and type(self.end) is int and max(abs(self.start), abs(self.end)) >= 2**53:
            return round(delta)
        return delta

    def time_at(self, x):
        if not _number(x):
            raise ValueError("Expected a finite coordinate.")
        fraction = x / self.width
        if fraction == 0:
            return self.start
        if fraction == 1:
            return self.end
        if not _number(self.end - self.start):
            return _lerp(self.start, self.end, fraction)
        return self.start + self._shift(fraction * (self.end - self.start))

    def _vertical(self, result, scale, *, dy=0, factor=1, anchor=None):
        if self.y_range is None or scale not in ("linear", "log"):
            raise ValueError("Vertical navigation requires bounds and a known scale.")
        a, b = self.y_range
        if scale == "log":
            if a <= 0:
                raise ValueError("Logarithmic bounds must be positive.")
            a, b = log10(a), log10(b)
        # Reuse the precision-preserving horizontal math with the pixel axis inverted.
        axis = PlotViewport(a, b, self.height, self.width)
        if dy:
            axis = axis.pan(-dy)
        else:
            axis = axis.zoom(factor, anchor=None if anchor is None else self.height - anchor)
        low, high = axis.start, axis.end
        if scale == "log":
            try:
                low, high = 10.0**low, 10.0**high
            except OverflowError as error:
                raise ValueError("Vertical zoom exceeds the logarithmic range.") from error
            if low <= 0:
                raise ValueError("Vertical zoom exceeds the logarithmic range.")
        return replace(result, y_range=(low, high))

    def zoom(self, factor=1, *, anchor=None, y_factor=1, y_anchor=None, scale="linear"):
        """Zoom independently about logical pixels measured from the top left."""
        anchor = self.width / 2 if anchor is None else anchor
        if (not _number(factor) or factor <= 0 or not _number(anchor) or not 0 <= anchor <= self.width
                or not _number(y_factor) or y_factor <= 0
                or y_anchor is not None and (not _number(y_anchor) or not 0 <= y_anchor <= self.height)):
            raise ValueError("Expected a positive zoom and an anchor inside the plot.")
        if y_factor != 1:
            result = self if factor == 1 else self.zoom(factor, anchor=anchor)
            return self._vertical(result, scale, factor=y_factor, anchor=y_anchor)
        span = self.end - self.start
        if not _number(span):
            t = anchor / self.width * (1 - 1 / factor)
            return replace(self, start=_lerp(self.start, self.end, t),
                           end=_lerp(self.start, self.end, t + 1 / factor))
        offset = anchor / self.width * (span - span / factor)
        return replace(self, start=self.start + self._shift(offset),
                       end=self.start + self._shift(offset + span / factor))

    def pan(self, dx=0, dy=0, *, scale="linear"):
        """Move the viewport right and down in logical pixels."""
        if not _number(dx) or not _number(dy):
            raise ValueError("Expected a finite pixel displacement.")
        if dy:
            return self._vertical(self.pan(dx) if dx else self, scale, dy=dy)
        if not _number(self.end - self.start):
            return replace(self, start=self.time_at(dx), end=self.time_at(self.width + dx))
        delta = self._shift((dx / self.width) * (self.end - self.start))
        return replace(self, start=self.start + delta, end=self.end + delta)


@dataclass(frozen=True, slots=True)
class PlotOverlay:
    markers: tuple
    bands: tuple


@dataclass(frozen=True, slots=True)
class PlotPick:
    index: int
    time: int | float
    values: Mapping


@dataclass(frozen=True, slots=True)
class PlotFrame:
    viewport: PlotViewport
    window: SeriesWindow
    mode: str
    scale: str
    grid: bool
    bounds: tuple | None
    x_ticks: tuple
    y_ticks: tuple
    paths: Mapping
    _source: object = field(default=None, compare=False, repr=False)
    aggregation: str = "minmax"
    # Nonempty only on mixed frames. Other channels still have window.pixels detail.
    refined_channels: tuple[str, ...] = ()

    def repaint(self, previous=None, *, overlay=None, padding_px=2, preview=False):
        """Plan physical layer updates from the last successfully presented PlotRepaint."""
        return _repaint(self, previous, overlay, padding_px, preview)

    def overlay(self, *, markers=(), bands=()):
        """Clip transient vertical markers and bands without rebuilding a curve."""
        view = self.viewport
        lines, boxes = [], []
        for x in markers:
            if not _number(x):
                raise ValueError("Invalid marker.")
            if view.start <= x <= view.end:
                lines.append(view.x(x))
        for a, b in bands:
            if not _number(a) or not _number(b) or a > b:
                raise ValueError("Invalid band.")
            if a <= view.end and b >= view.start:
                boxes.append((view.x(max(a, view.start)), view.x(min(b, view.end))))
        return PlotOverlay(tuple(lines), tuple(boxes))


class PlotModel:
    """One trusted host owns a stable series and hands complete frames to its renderer."""

    def __init__(self, series, *, mode="line", scale="linear", grid=True, motion_stride=3, motion_columns=0,
                 aggregation="minmax", align_motion=False):
        if type(series) is not TimeSeries or mode not in ("line", "points", "step"):
            raise ValueError("Expected a time series and a supported display mode.")
        if scale not in ("linear", "log") or type(grid) is not bool:
            raise ValueError("Invalid scale or grid setting.")
        if type(motion_stride) is not int or not 1 <= motion_stride <= 64:
            raise ValueError("Expected 1 to 64 physical columns per moving bucket.")
        if type(motion_columns) is not int or motion_columns < 0:
            raise ValueError("Expected a nonnegative shared motion column budget.")
        if aggregation not in ("minmax", "m4"):
            raise ValueError("Expected minmax or m4 display aggregation.")
        if type(align_motion) is not bool:
            raise TypeError("Expected a boolean motion alignment option.")
        self.align_motion = align_motion
        self.aggregation = aggregation
        self.motion_columns = motion_columns
        self.motion_stride = motion_stride
        self.series = series
        self.mode, self.scale, self.grid = mode, scale, grid
        self._last = None

    @classmethod
    def from_component(cls, node, series):
        if node.descriptor.type_id != "core.plot" or node.descriptor.version != 1:
            raise ValueError("Expected a planned core.plot v1 component.")
        return cls(series, **dict(node.properties))

    def pick(self, viewport, x, *, channels=None):
        if self.series is None:
            raise ScopeClosed("Plot is closed.")
        if not _number(x) or not 0 <= x <= viewport.width:
            raise ValueError("Pick must fall inside the plot.")
        first = bisect_left(self.series.times, viewport.start)
        stop = bisect_right(self.series.times, viewport.end)
        if first == stop:
            return None
        i = min(stop - 1, max(first, self.series.nearest(viewport.time_at(x))))
        names = self.series.channels if channels is None else channels
        return PlotPick(i, self.series.times[i], MappingProxyType({k: self.series.values(k)[i] for k in names}))

    def request(self, queue, viewport, *, channels=None, current=None, max_points=1_000_000):
        """Publish a coarser response first. Refine only if no newer request arrives."""
        names = None if channels is None else tuple(channels)

        def exact(ctx):
            return self.frame(viewport, channels=names, max_points=max_points)

        if self.motion_stride == 1 and not self.motion_columns:
            return queue.request(exact, current=current)
        return queue.request(lambda ctx: self.frame(viewport, channels=names, moving=True, max_points=max_points),
                             refine=exact, current=current)

    def frame(self, viewport, *, channels=None, full=False, moving=False, max_points=1_000_000):
        """Coordinates are logical pixels from top left. The adapter clips at the plot edges."""
        return self._frame(viewport, channels=channels, full=full, moving=moving,
                           max_points=max_points, columns=self.motion_columns)

    def _frame(self, viewport, *, channels, full, moving, max_points, columns, refinement=None):
        _check()
        if self.series is None:
            raise ScopeClosed("Plot is closed.")
        names = self.series.channels if channels is None else tuple(channels)
        if type(viewport) is not PlotViewport or type(full) is not bool or type(max_points) is not int:
            raise TypeError("Expected a PlotViewport and boolean full flag.")
        if type(moving) is not bool or (full and moving):
            raise ValueError("Choose either export or motion detail.")
        stride = self.motion_stride if moving else 1
        width = None if full else viewport.width / stride
        ratio = viewport.pixel_ratio
        if moving and columns and names:
            # Share work across visible channels. Preserve every run, even
            # when the number of gaps exceeds the nominal display budget.
            per_channel = max(1, columns // len(names))
            if width * ratio > per_channel:
                width, ratio = per_channel, 1
        align = (moving and self.align_motion and self.aggregation == "m4"
                 and ceil(width*ratio) < ceil(viewport.width*viewport.pixel_ratio))
        key = (self.series, viewport, names, self.mode, self.scale, self.grid, max_points, width, ratio,
               align, self.aggregation)
        self.series._open()
        if not full and self._last is not None and self._last[0] == key:
            return self._last[1]
        if not full and self._last is not None:
            prior_key, prior = self._last
            if (prior_key[0] is self.series and prior_key[2:] == key[2:] and not prior.refined_channels
                    and (prior.viewport.start, prior.viewport.end) == (viewport.start, viewport.end)):
                # Vertical motion changes projection only. Guard even a cached window.
                frame = self._project(viewport, prior.window)
                self.series._open()
                _check()
                self._last = key, frame
                return frame
        if refinement is None:
            previous = None
            if not full and self.aggregation == "m4" and self._last is not None:
                # Only a complete frame produced here can supply original samples.
                prior = self._last[1]
                if (prior._source() is self.series and prior.aggregation == "m4"
                        and prior.scale == self.scale and prior.mode == self.mode
                        and not prior.refined_channels and prior.window._edges
                        and tuple(prior.window.curves) == names):
                    previous = prior.window
            window = self._window(viewport, width, ratio, names, max_points, previous, align)
            frame = self._project(viewport, window)
        else:
            with self.series._share_columns():
                frame = self._refine(viewport, names, max_points, columns, key, *refinement)
        _check()
        if not full:
            self._last = key, frame
        return frame

    def _window(self, viewport, width, ratio, names, limit, previous=None, align=False):
        opts = dict(width=width, pixel_ratio=ratio, channels=names, positive_only=self.scale == "log",
                    neighbors=self.mode != "points", max_points=limit, aggregation=self.aggregation)
        if previous is not None or align:
            return self.series._window(viewport.start, viewport.end, previous=previous,
                                       align_motion=align, **opts)
        return self.series.window(viewport.start, viewport.end, **opts)

    def _refine(self, view, names, limit, columns, key, order, batch, publish, budget, priority):
        # A motion frame already preserves exact visible extrema and neighbours.
        # Keep its projection across batches, even when the tallest peak is last.
        if (self._last is not None and self._last[0][:7] == key[:7]
                and self._last[0][-1] == self.aggregation):
            base = self._last[1]
        else:
            base = self._frame(view, channels=names, full=False, moving=True,
                               max_points=limit, columns=columns)
            if base.window.pixels < ceil(view.width * view.pixel_ratio):
                publish(base)
        pixels = ceil(view.width * view.pixel_ratio)
        if base.window.pixels == pixels:
            return base
        # A dense FIFO can fill the gap between a sparse gesture preview and
        # per-channel precision using a single additional page-aligned pass.
        # Explicit priority always goes straight to the requested curves.
        stream = self.series._stream
        if not priority and stream is not None and self.align_motion and self.aggregation == "m4":
            width = stream._level(base.window, pixels, len(names), limit, self.scale == "log")
            if width:
                _check()
                part = self._window(view, width, 1, names, limit, align=True)
                base = self._project(view, part)
                publish(base)
        curves = dict(base.window.curves)
        paths = dict(base.paths)
        preview_points = sum(len(c.points) for c in curves.values())
        exact_points = 0
        projection = replace(view, y_range=base.bounds)
        done, cost = 0, None
        while done < len(names):
            _check()
            # Give the first priority curve its own opportunity to be shown.
            allowance = budget()
            count = batch if done else 1
            if allowance is not None and cost and cost*count > allowance:
                count = min(count, max(1, int(allowance/cost)))
            stop = min(priority if done < priority else len(names), done + count)
            subset = order[done:stop]
            started = perf_counter()
            part = self._window(view, view.width, view.pixel_ratio, subset, limit - exact_points)
            for name, curve in part.curves.items():
                preview_points -= len(curves[name].points)
                exact_points += len(curve.points)
                curves[name] = curve
            paths.update(self._project(projection, part).paths)
            elapsed = (perf_counter()-started)*1000/len(subset)
            # Shrink immediately after a slow batch, grow conservatively.
            cost = elapsed if cost is None or elapsed >= cost else .75*cost + .25*elapsed
            done = stop
            last = done == len(names)
            if not last and exact_points + preview_points > limit:
                # Individual preview buckets need not be nested in exact ones.
                continue
            window = replace(base.window, pixels=pixels if last else base.window.pixels,
                             curves=MappingProxyType(curves.copy()), _edges=part._edges if last else ())
            frame = replace(base, window=window, paths=MappingProxyType(paths.copy()),
                            refined_channels=() if last else order[:done])
            if last:
                return frame
            publish(frame)

    def _project(self, viewport, window):
        log = self.scale == "log"
        ranges = [r for c in window.curves.values() if (r := _visible_range(c, viewport, self.mode, log))]
        bounds = viewport.y_range
        if bounds is None and ranges:
            a, b = min(v[0] for v in ranges), max(v[1] for v in ranges)
            if a == b:
                previous = a
                if log:
                    a, b = a / 2, b * 2
                else:
                    pad = max(1.0, abs(a) * 0.05)
                    a, b = a - pad, b + pad
                if not _number(a) or (log and a == 0):
                    a = previous
                if not _number(b):
                    b = previous
            bounds = (a, b)
        nx = max(1, min(12, int(viewport.width / 90)))
        xticks = tuple((viewport.width * (i / nx), viewport.time_at(viewport.width * (i / nx)))
                       for i in range(nx + 1))
        yticks, paths = (), {}
        if bounds is not None:
            a, b = bounds
            if not _ordered(a, b) or (log and a <= 0):
                raise ValueError("Expected finite distinct limits in the scale domain.")
            if log:
                a, b = log10(a), log10(b)
            if b <= a:
                raise ValueError("Scale cannot distinguish the limits.")
            width, height = viewport.width, viewport.height
            x0, dx, dy = viewport.start, viewport.end - viewport.start, a - b
            simple = _number(dx) and _number(dy)
            # With these bounds even (2e70 / 1e-70) * 1e70 stays finite.
            # Ordered times and curve bounds cover all but the two neighbors.
            linear = (simple and not log and dx >= 1e-70 and -dy >= 1e-70
                      and max(abs(x0), abs(b), width, height) < 1e70)
            ny = max(1, min(12, int(height / 55)))
            yticks = tuple((height * ((ny - i) / ny),
                            _log_value(_lerp(a, b, i / ny)) if log else _lerp(a, b, i / ny))
                           for i in range(ny + 1))
            for name, curve in window.curves.items():
                raw = curve.points
                if (linear and curve.bounds and 0 < len(raw) <= 1024 and None not in raw
                        and max(abs(raw[0][0]), abs(raw[-1][0]), abs(raw[0][1]), abs(raw[-1][1]),
                                abs(curve.bounds[0]), abs(curve.bounds[1])) < 1e70):
                    _check()
                    paths[name] = tuple([((x-x0)/dx*width, (y-b)/dy*height) for x, y in raw])
                    continue
                points = []
                for i, point in enumerate(curve.points):
                    if i % 1024 == 0:
                        _check()
                    if point is None:
                        points.append(None)
                        continue
                    x, y = point
                    if log:
                        y = log10(y)
                    if simple:
                        # Subtract first to retain the low bits of integer clocks.
                        px = (x - x0) / dx * viewport.width
                        py = (y - b) / dy * height
                    if not simple or not isfinite(px) or not isfinite(py):
                        px = viewport.x(x)
                        py = _fraction(y, b, a) * height
                    if not isfinite(px) or not isfinite(py):
                        raise ValueError("Coordinates exceed display precision.")
                    points.append((px, py))
                paths[name] = tuple(points)
        frame = PlotFrame(viewport, window, self.mode, self.scale, self.grid, bounds,
                          xticks, yticks, MappingProxyType(paths), ref(self.series), self.aggregation)
        _check()
        return frame

    def close(self):
        self._last = None
        self.series = None


@dataclass(frozen=True, slots=True)
class PlotRepaint:
    """Cache only the latest plan. Damage uses half-open physical columns."""
    frame: PlotFrame
    overlay: PlotOverlay
    padding_px: int
    size: tuple[int, int]
    background: bool
    grid: bool
    axes: bool
    shift_px: int
    curve_damage: tuple
    overlay_damage: tuple
    provisional: bool


def _overlay_damage(old, new, width, ratio, padding):
    if old == new:
        return ()
    regions = []
    for overlay in (old, new):
        bands = () if old.bands == new.bands else overlay.bands
        markers = () if old.markers == new.markers else ((x, x) for x in overlay.markers)
        for a, b in (*bands, *markers):
            left = max(0, floor(a * ratio) - padding)
            right = min(width, floor(b * ratio) + padding + 1)
            if left < right:
                regions.append((left, right))
    merged = []
    for left, right in sorted(regions):
        if merged and left <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], right)
        else:
            merged.append((left, right))
    return tuple(merged)


def _pan_shift(old, new, width):
    a, b = old.viewport, new.viewport
    span = b.end - b.start
    if (old.refined_channels or new.refined_channels
            or new._source is None or old._source is None or new._source() is None
            or old._source() is not new._source() or old.window.revision != new.window.revision
            or old.window.pixels != new.window.pixels or old.bounds != new.bounds or old.aggregation != new.aggregation
            or old.scale != new.scale or old.mode != new.mode or tuple(old.paths) != tuple(new.paths)
            or a.end - a.start != span or not _number(span)):
        return 0
    if b.start >= a.end or a.start >= b.end:
        return 0
    delta = (a.start - b.start) / span * b.width * b.pixel_ratio
    if not isfinite(delta) or abs(delta - round(delta)) > 1e-8 or abs(delta) >= width:
        return 0
    return round(delta)


def _geometry(view):
    return view.width, view.height, view.pixel_ratio


def _grid(frame):
    return tuple(x for x, _ in frame.x_ticks), tuple(y for y, _ in frame.y_ticks)


def _repaint(frame, previous, overlay, padding, preview):
    if previous is not None and type(previous) is not PlotRepaint:
        raise TypeError("Expected the last presented repaint plan.")
    if overlay is None:
        overlay = PlotOverlay((), ())
    if type(overlay) is not PlotOverlay or type(preview) is not bool:
        raise TypeError("Invalid overlay or preview flag.")
    if type(padding) is not int or padding < 0:
        raise ValueError("Expected nonnegative physical padding.")
    view = frame.viewport
    size = ceil(view.width * view.pixel_ratio), ceil(view.height * view.pixel_ratio)
    width = size[0]
    full = ((0, width),)
    old = previous.frame if previous is not None else None
    if old is None or previous.padding_px != padding or _geometry(old.viewport) != _geometry(view):
        return PlotRepaint(frame, overlay, padding, size, True, True, True, 0, full, full, False)
    axes = (old.x_ticks, old.y_ticks, old.scale) != (frame.x_ticks, frame.y_ticks, frame.scale)
    grid = old.grid != frame.grid or (frame.grid and _grid(old) != _grid(frame))
    damage = _overlay_damage(previous.overlay, overlay, width, view.pixel_ratio, padding)
    shift, curves, provisional = 0, full, False
    if frame is old and (preview or not previous.provisional):
        curves, provisional = (), previous.provisional
    elif preview:
        shift = _pan_shift(old, frame, width)
        if shift and abs(shift) + padding < width:
            curves = ((0, shift + padding),) if shift > 0 else ((width + shift - padding, width),)
            provisional = True
        else:
            shift = 0
    return PlotRepaint(frame, overlay, padding, size, False, grid, axes, shift, curves, damage, provisional)
