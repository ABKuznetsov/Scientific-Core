"""Standard 2D plotting tools with editable data-coordinate drawings."""
from dataclasses import dataclass, replace
from math import log10

from ..data import TimeSeries, UniformAxis
from ..data.series import _check, _number
from ..graphics import Geometry, Graphic, GraphicsWorkspace, Style, Transform
from ..ui_model import PlotFrame, PlotModel, PlotNavigation, PlotPick, PlotViewport

__all__ = ("PlotWorkspace", "PlotModel", "PlotFrame", "PlotNavigation", "PlotViewport",
           "TimeSeries", "UniformAxis", "Geometry", "Graphic", "Transform", "Style", "Measurement", "histogram")


def histogram(edges, heights, *, baseline=0):
    """Make an outline of supplied bins, preserving unequal widths and signed heights."""
    edges, heights = tuple(edges), tuple(heights)
    if (not heights or len(edges) != len(heights) + 1 or not _number(baseline)
            or not all(map(_number, edges)) or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError("Expected one more increasing edge than bin heights.")
    points = [(edges[0], baseline)]
    for i, value in enumerate(heights):
        if not i % 1024:
            _check()
        points.extend(((edges[i], value), (edges[i+1], value)))
    points.append((edges[-1], baseline))
    return Geometry("polygon", points)


@dataclass(frozen=True, slots=True)
class Measurement:
    first: PlotPick
    last: PlotPick
    dx: int | float
    dy: int | float


class PlotWorkspace(GraphicsWorkspace):
    """One aligned multichannel series, one viewport and an editable 2D foreground."""
    def __init__(self, series, viewport, *, mode="line", scale="linear", grid=True,
                 motion_stride=3, motion_columns=0, max_points=1_000_000, current=None, history=32,
                 aggregation="m4", align_motion=False):
        if type(viewport) is not PlotViewport or type(series) is not TimeSeries:
            raise TypeError("Expected a time series and viewport.")
        if type(max_points) is not int or max_points < 0:
            raise ValueError("Invalid point limit.")
        super().__init__(2, revision=series._revision, current=current, history=history)
        self._model = PlotModel(series, mode=mode, scale=scale, grid=grid,
                                motion_stride=motion_stride, motion_columns=motion_columns,
                                aggregation=aggregation, align_motion=align_motion)
        self._prepared = None
        self._navigation = None
        self._max_points = max_points
        self._home = self._view = viewport
        colors = ("#146b8c", "#c15b27", "#467747", "#75509a", "#a23b65", "#846523")
        self._styles = {name: Style(colors[i % len(colors)]) for i, name in enumerate(series.channels)}
        self._hidden = set()

    @property
    def viewport(self):
        return self._view

    def set_view(self, viewport):
        self._editable()
        if type(viewport) is not PlotViewport:
            raise TypeError("Expected a plot viewport.")
        if self._model.scale == "log" and viewport.y_range and viewport.y_range[0] <= 0:
            raise ValueError("Logarithmic bounds must be positive.")
        self._view = viewport

    def _navigation_view(self, vertical):
        self._editable()
        if not vertical or self._view.y_range is not None:
            return self._view
        self._model.series._open()
        # Freeze the visible scale on the first vertical gesture, including during refinement.
        prior = self._last.repaint.frame if self._last is not None else None
        if prior is None or prior.viewport != self._view:
            prior = self.frame()
        if prior.bounds is None:
            raise ValueError("Set vertical bounds before navigating an empty plot.")
        return replace(self._view, y_range=prior.bounds)

    def pan(self, dx=0, dy=0):
        """Move the viewport right and down. Vertical motion freezes automatic bounds."""
        self.set_view(self._navigation_view(dy).pan(dx, dy, scale=self._model.scale))

    def zoom(self, factor=1, *, anchor=None, y_factor=1, y_anchor=None):
        """Scale X and Y independently around a logical cursor position."""
        view = self._navigation_view(y_factor != 1)
        self.set_view(view.zoom(factor, anchor=anchor, y_factor=y_factor, y_anchor=y_anchor,
                                scale=self._model.scale))

    def preview_transform(self):
        """Temporary screen transform of the last accepted curve layer while navigation runs."""
        self._check()
        self._model.series._open()
        if self._last is None or self._last._layout is not self._layout:
            return None
        base = self._last.repaint.frame
        old, new = base.viewport, self._view
        if ((old.width, old.height, old.pixel_ratio) != (new.width, new.height, new.pixel_ratio)
                or old.start >= new.end or old.end <= new.start):
            return None
        span = new.end - new.start
        if not _number(span) or not _number(old.end - old.start):
            return None
        scale = (old.end - old.start) / span
        if not .8 <= scale <= 1.25:
            return None
        shift = (old.start - new.start) / span * new.width
        if not _number(shift):
            return None
        sy, ty = 1, 0
        if new.y_range != old.y_range:
            if new.y_range is None or base.bounds is None:
                return None
            a, b = base.bounds
            c, d = new.y_range
            if self._model.scale == "log":
                a, b, c, d = map(log10, (a, b, c, d))
            if a >= d or c >= b or d <= c or not _number(d-c) or not _number(b-a):
                return None
            sy, ty = (b-a)/(d-c), (d-b)/(d-c)*new.height
            if not .8 <= sy <= 1.25 or not _number(ty):
                return None
        return Transform(((scale, 0, shift), (0, sy, ty)))

    def reset(self):
        self.set_view(self._home)

    def autoscale(self):
        """Track the y range of all channels. Visibility changes keep the scale stable."""
        self.set_view(replace(self._view, y_range=None))

    def curve(self, name, *, style=None, visible=None):
        self._editable()
        if name not in self._styles:
            raise KeyError(name)
        if visible is not None and type(visible) is not bool:
            raise TypeError("Expected boolean visibility.")
        if style is not None:
            if type(style) is not Style:
                raise TypeError("Expected a style.")
            self._styles[name] = style
        if visible is not None:
            (self._hidden.discard if visible else self._hidden.add)(name)
        self._layout = object()

    def pick(self, x, *, channels=None):
        """Read a nearest original sample using a horizontal logical pixel."""
        self._source_idle()
        result = self._model.pick(self._view, x, channels=channels)
        self._check()
        return result

    def measure(self, name, x0, x1):
        a = self.pick(x0, channels=(name,))
        b = self.pick(x1, channels=(name,))
        if a is None or b is None or not _number(a.values[name]) or not _number(b.values[name]):
            raise ValueError("Measurement requires two valid source samples.")
        return Measurement(a, b, b.time - a.time, b.values[name] - a.values[name])

    def navigation(self, *, refine_batch=4, refine_ms="auto", priority=(), resource_group=None, memory_bytes=0,
                   target_ms="auto", settle_ms=80, initial_columns=1200, refresh_hz=60, min_fps=30):
        """Bind one background controller. Pass its replies to plan or render with sample=."""
        self._editable()
        if self._navigation is not None and not self._navigation._queue.closed:
            raise RuntimeError("Close the current navigation controller before rebinding.")
        guard = self._current
        controller = PlotNavigation(
            self._model, current=None if guard is None else lambda: guard() is True,
            refine_batch=refine_batch, refine_ms=refine_ms, priority=priority, resource_group=resource_group,
            memory_bytes=memory_bytes, max_points=self._max_points, target_ms=target_ms,
            settle_ms=settle_ms, initial_columns=initial_columns, refresh_hz=refresh_hz, min_fps=min_fps)
        self._navigation = controller
        self._prepared = None
        return controller

    def _source_idle(self):
        self._check()
        if self._navigation is not None and self._navigation.busy:
            raise RuntimeError("Use a navigation sample until the plot worker is idle.")

    def frame(self, *, moving=False, full=False):
        self._source_idle()
        self._model.series._open()
        if (full is False and self._prepared is not None and self._prepared[0] == self._view
                and self._prepared[1] is moving):
            return self._prepared[2]
        result = self._model.frame(self._view, moving=moving, full=full, max_points=self._max_points)
        self._check()
        if not full:
            self._prepared = (self._view, moving, result)
        return result

    def plan(self, previous=None, *, markers=(), bands=(), moving=False, full=False, sample=None):
        if sample is None:
            frame = self.frame(moving=moving, full=full)
        else:
            self._check()
            nav = self._navigation
            if moving or full or nav is None or not nav._accepts(sample):
                raise ValueError("Expected this workspace's latest navigation sample.")
            self._model.series._open()
            frame = sample.frame
            moving = not sample.final and not frame.refined_channels
            if sample.final:
                self._prepared = frame.viewport, False, frame
        return super().plan(previous, frame=frame, overlay=frame.overlay(markers=markers, bands=bands),
                            styles=self._styles, hidden=self._hidden, preview=moving)

    def svg(self, *, markers=(), bands=(), full=False):
        """Return a self-contained SVG. Full detail is bounded by the same point limit."""
        from .svg import export
        result = export(self.plan(markers=markers, bands=bands, full=full))
        self._check()
        return result

    def close(self):
        if self._navigation is not None:
            self._navigation.close()
            self._navigation = None
        super().close()
        self._prepared = None
        self._model.close()
        self._styles.clear()
        self._hidden.clear()
