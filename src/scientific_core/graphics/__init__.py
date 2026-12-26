"""Single-owner, transient editing and retained presentation in two or three dimensions."""
from collections import deque
from dataclasses import dataclass, replace
from math import dist
from types import MethodType

from ..data.series import _check, _number
from ..identity import RevisionRef
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed, _ScopedView
from ..ui_model import SceneFrame, SceneInstance, SceneModel, SceneNavigation, SceneView
from .geometry import Geometry, Graphic, Style, Transform, _dimension, _vector
from .rendering import CurveBuffer, Draw, ImageLayer, ImageUpdate, RenderPlan, prepare

__all__ = ("Geometry", "Graphic", "GraphicsWorkspace", "Style", "Transform", "Draw", "RenderPlan",
           "CurveBuffer", "ImageLayer", "ImageUpdate",
           "SceneInstance", "SceneFrame", "SceneModel", "SceneNavigation", "SceneView", "VertexHit")


@dataclass(frozen=True, slots=True)
class VertexHit:
    key: str
    index: int
    point: tuple
    distance: float


class GraphicsWorkspace(_ScopedView):
    """One local presentation target. The host owns the source and commits scientific edits."""
    def __init__(self, dimensions, *, revision=None, current=None, history=32):
        self._dimensions = _dimension(dimensions)
        if revision is not None and type(revision) is not RevisionRef:
            raise TypeError("Expected an exact revision.")
        if current is not None and not callable(current):
            raise TypeError("Expected a currency guard.")
        if type(history) is not int or history < 0:
            raise ValueError("Invalid history capacity.")
        self._revision = revision
        self._current = current
        self._owner = object()
        self._layout = object()
        self._undo, self._redo = deque(maxlen=history), deque(maxlen=history)
        self._items = {}
        self._layers = {}
        self._selection = frozenset()
        self._closed = self._busy = False
        self._last = self._renderer = None
        self._preview = None

    @property
    def dimensions(self):
        return self._dimensions

    @property
    def revision(self):
        return self._revision

    @property
    def selection(self):
        return self._selection

    def _check(self):
        _check()
        if self._closed:
            raise ScopeClosed("Graphics workspace is closed.")
        if self._current is not None and self._current() is not True:
            raise PermissionError("Presentation is no longer current.")
        if self._closed:
            raise ScopeClosed("Graphics workspace is closed.")

    def _editable(self):
        if self._busy:
            raise RuntimeError("Reentrant graphics update.")
        self._check()

    def _commit(self, items, layers):
        self._editable()
        if self._preview is None:
            self._undo.append((self._items, self._layers))
            self._redo.clear()
        self._items, self._layers = items, layers
        self._layout = object()
        self._selection = self._selection.intersection(items)

    def begin_preview(self):
        """Hold one original drawing for the duration of a drag."""
        self._editable()
        if self._preview is not None:
            raise RuntimeError("A preview is already active.")
        self._preview = self._items, self._layers, self._selection

    def finish_preview(self, *, accept):
        """Keep at most one local undo step. Only the host can commit a scientific revision."""
        if type(accept) is not bool:
            raise TypeError("Expected boolean acceptance.")
        if self._preview is None or self._busy:
            raise RuntimeError("No editable preview.")
        if accept:
            self._editable()
            items, layers, _ = self._preview
            if (self._items != items or tuple(self._items) != tuple(items)
                    or tuple(self._layers.items()) != tuple(layers.items())):
                self._undo.append((items, layers))
                self._redo.clear()
        else:
            self._items, self._layers, self._selection = self._preview
            self._layout = object()
        self._preview = None

    def put(self, *graphics):
        """Insert or replace a batch as one undoable edit."""
        self._editable()
        items, layers = self._items.copy(), self._layers.copy()
        seen = set()
        for g in graphics:
            if type(g) is not Graphic or g.geometry.dimensions != self.dimensions or g.key in seen:
                raise ValueError("Expected distinct compatible graphics.")
            seen.add(g.key)
            items[g.key] = g
            layers.setdefault(g.layer, True)
        if graphics:
            self._commit(items, layers)

    def get(self, key):
        self._check()
        return self._items[key]

    def remove(self, *keys):
        self._editable()
        items = self._items.copy()
        for key in keys:
            del items[key]
        if keys:
            self._commit(items, self._layers)

    def layer(self, name, *, visible=True, front=False):
        """Set layer visibility and optionally move it to the front."""
        self._editable()
        _check_identifier(name, "Layer")
        if type(visible) is not bool or type(front) is not bool:
            raise TypeError("Expected boolean layer flags.")
        layers = self._layers.copy()
        if front:
            layers.pop(name, None)
        layers[name] = visible
        if tuple(layers.items()) != tuple(self._layers.items()):
            self._commit(self._items, layers)

    def visible(self):
        self._check()
        groups = {name: [] for name, enabled in self._layers.items() if enabled}
        for item in self._items.values():
            if item.layer in groups:
                groups[item.layer].append(item)
        return tuple(item for group in groups.values() for item in group)

    def select(self, keys):
        self._editable()
        selection = frozenset(keys)
        if not selection.issubset(self._items):
            raise KeyError("Unknown selection.")
        if self._selection != selection:
            self._selection = selection
            self._layout = object()

    def transform(self, operation, *, keys=None):
        """Transform the selection or an explicit group without rewriting any vertex."""
        self._editable()
        if type(operation) is not Transform or len(operation.rows) != self.dimensions:
            raise ValueError("Incompatible transform.")
        group = self.selection if keys is None else keys
        self.put(*(replace(g, transform=g.transform.then(operation))
                   for g in (self._items[key] for key in group)))

    def vertex(self, key, index, coordinates):
        item = self.get(key)
        new = item.geometry.with_vertex(index, coordinates)
        if new is not item.geometry:
            self.put(replace(item, geometry=new))

    def nearest(self, point, radius):
        """Exact world-space vertex search. Ties prefer the frontmost visible graphic."""
        point = _vector(point, self.dimensions)
        if not _number(radius) or radius < 0:
            raise ValueError("Invalid search radius.")
        hit = None
        for item in reversed(self.visible()):
            for i, vertex in enumerate(item.geometry.vertices):
                if not i % 1024:
                    _check()
                pos = item.transform.apply(vertex)
                d = dist(point, pos)
                if d <= radius and (hit is None or d < hit.distance):
                    hit = VertexHit(item.key, i, pos, d)
        self._check()
        return hit

    def _restore(self, source, target):
        self._editable()
        if self._preview is not None:
            raise RuntimeError("Finish the preview before navigating history.")
        if not source:
            return False
        target.append((self._items, self._layers))
        self._items, self._layers = source.pop()
        self._layout = object()
        self._selection = self._selection.intersection(self._items)
        return True

    def undo(self):
        return self._restore(self._undo, self._redo)

    def redo(self):
        return self._restore(self._redo, self._undo)

    def plan(self, previous=None, *, frame=None, overlay=None, styles=None, hidden=(),
             camera=None, preview=False, image=None):
        """Build a patch relative to an acknowledged plan, or a full reset."""
        self._check()
        result = prepare(self, previous, frame, overlay, styles, hidden, camera, preview, image)
        self._check()
        return result

    def invalidate(self):
        """Drop a lost backend context. The next presentation sends all live resources."""
        self._editable()
        self._renderer = self._last = None

    def drawing_svg(self, viewport):
        """Export visible 2D drawings in a linear viewport with an explicit y range."""
        from ..plot.svg import drawing
        self._check()
        if self.dimensions != 2:
            raise ValueError("SVG drawing export requires a 2D workspace.")
        result = drawing(self.visible(), viewport)
        self._check()
        return result

    def render(self, renderer, **options):
        """A stable callable accepts an entire patch with True. No-op patches are skipped."""
        self._editable()
        if not callable(renderer):
            raise TypeError("Expected a callable renderer.")
        self._busy = True
        try:
            same = self._renderer is renderer or (
                type(renderer) is MethodType and type(self._renderer) is MethodType
                and self._renderer.__self__ is renderer.__self__
                and self._renderer.__func__ is renderer.__func__)
            plan = self.plan(self._last if same else None, **options)
            if plan.changed and renderer(plan) is not True:
                raise RuntimeError("Presentation was not acknowledged.")
            if not self._closed:
                self._last, self._renderer = plan, renderer
            return plan
        finally:
            self._busy = False

    def close(self):
        self._closed = True
        self._preview = None
        self._undo.clear()
        self._redo.clear()
        self._items, self._layers = {}, {}
        self._selection = frozenset()
        self._last = self._renderer = self._current = None
        self._release_owner()
