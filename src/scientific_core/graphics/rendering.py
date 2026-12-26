"""Backend-independent changes relative to the last acknowledged presentation."""
from dataclasses import dataclass, field
from math import copysign
from struct import Struct
from types import MappingProxyType

from ..data import VirtualArray, WindowDelta
from ..data.series import _check, _number
from ..runtime.diagnostics import _counters
from ..ui_model import PlotFrame, PlotRepaint, SceneFrame, SceneView
from .geometry import Style, Transform

_EMPTY = MappingProxyType({})
_VERTICES = {"f": Struct("=ff"), "d": Struct("=dd")}


@dataclass(frozen=True, slots=True)
class ImageLayer:
    """A two-dimensional array in (row, column) order. Color mapping belongs to the host."""
    array: VirtualArray
    region: tuple[slice, slice]

    def __post_init__(self):
        if type(self.array) is not VirtualArray or len(self.array.shape) != 2:
            raise TypeError("Expected a two-dimensional virtual array.")
        self.array._selection(self.region)


@dataclass(frozen=True, slots=True)
class ImageUpdate:
    dtype: str
    byte_order: str
    delta: WindowDelta


@dataclass(frozen=True, slots=True)
class Draw:
    key: tuple
    resource: int
    mode: str
    transform: Transform | None = None
    style: Style | None = None
    label: str = ""
    selected: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class CurveBuffer:
    """Source-space vertices relative to a stable origin. All ranges count vertices."""
    name: str
    handle: int
    origin: tuple
    format: str
    runs: tuple
    copies: tuple
    writes: tuple
    _points: tuple = field(repr=False)
    _indices: tuple = field(repr=False)
    _token: object = field(repr=False)
    _source_bytes: int = field(repr=False)
    _raw: tuple | None = field(default=None, repr=False)

    @property
    def unchanged(self):
        """The accepted source-coordinate bytes can stay in their current slot."""
        return bool(self.copies) and not self.writes and self.nbytes == self._source_bytes and all(
            src == dst for src, dst, _ in self.copies)

    @property
    def nbytes(self):
        return len(self._points) * _VERTICES[self.format].size

    @property
    def reused_bytes(self):
        return sum(n for _, _, n in self.copies) * _VERTICES[self.format].size

    def write_into(self, destination, *, previous=None):
        """Assemble all vertices in a fresh slot using an accepted source buffer."""
        if self.copies:
            if previous is None:
                raise ValueError("The previous source-coordinate buffer is required.")
            size = _VERTICES[self.format].size
            with memoryview(destination).cast("B") as target, memoryview(previous).cast("B") as source:
                if target.readonly:
                    raise TypeError("Expected a writable buffer.")
                if target.obj is source.obj:
                    raise ValueError("Use separate storage for pending and accepted vertices.")
                if target.nbytes < self.nbytes or source.nbytes < self._source_bytes:
                    raise BufferError("Incomplete vertex buffer.")
                for src, dst, count in self.copies:
                    _check()
                    target[dst*size:(dst+count)*size] = source[src*size:(src+count)*size]
                if (metrics := _counters()) is not None:
                    metrics.vertex_bytes_copied += self.reused_bytes
        self.write_changes(destination)

    def write_changes(self, destination):
        """Fill only the new spans. The adapter copies the others from its accepted buffer."""
        vertex = _VERTICES[self.format]
        x0, y0 = self.origin
        with memoryview(destination).cast("B") as target:
            if target.readonly:
                raise TypeError("Expected a writable buffer.")
            if target.nbytes < self.nbytes:
                raise BufferError("Reserve the complete new curve before applying changes.")
            _check()
            for start, count in self.writes:
                for i in range(start, start+count):
                    if not i % 1024:
                        _check()
                    x, y = self._points[i]
                    vertex.pack_into(target, i * vertex.size, x-x0, y-y0)
            _check()
            if (metrics := _counters()) is not None:
                metrics.vertex_bytes_written += self.nbytes - self.reused_bytes


def _curve_buffer(plan, name, previous, origin, fmt):
    if type(plan._frame) is not PlotFrame:
        raise TypeError("Expected a plot frame.")
    handle = plan.draws["curve", name].resource
    if previous is not None:
        if (type(previous) is not CurveBuffer or previous._token is not plan._base
                or previous.name != name):
            raise ValueError("Expected the curve buffer from the acknowledged base plan.")
    if fmt is None:
        fmt = previous.format if previous is not None else "d"
    if fmt not in ("f", "d"):
        raise ValueError("Expected f32 or f64 vertex components.")
    if origin is None:
        origin = previous.origin if previous is not None else (plan._frame.viewport.start, 0)
    if type(origin) is not tuple or len(origin) != 2 or not all(map(_number, origin)):
        raise ValueError("Expected two finite origin coordinates.")
    curve = plan._frame.window.curves[name]
    points, indices = curve.points, curve.indices
    compatible = (previous is not None and previous.format == fmt
                  and all(type(a) is type(b) and a == b and (a or copysign(1, a) == copysign(1, b))
                          for a, b in zip(previous.origin, origin)))
    if compatible and previous._raw is points:
        _check()
        copies = ((0, 0, len(previous._points)),) if previous._points else ()
        return CurveBuffer(name, handle, origin, fmt, previous.runs, copies, (),
                           previous._points, previous._indices, plan._token, previous.nbytes, points)
    runs, copies, writes = [], [], []
    if None in indices:
        # Separators occupy no buffer space. Never join runs across missing samples.
        packed = []
        start = 0
        for i, point in enumerate(points):
            if not i % 1024:
                _check()
            if point is not None:
                packed.append(point)
            elif len(packed) > start:
                runs.append((start, len(packed)-start))
                start = len(packed)
        if len(packed) > start:
            runs.append((start, len(packed)-start))
        points, indices = tuple(packed), ()
    elif points:
        runs.append((0, len(points)))
    if compatible and previous._indices and indices:
        # A shared immutable sample is the proof of equality. Never infer reuse
        # from a screen translation, floating coordinate equality or an index alone.
        old = previous._indices
        j = i = 0
        while i < len(indices) and j < len(old):
            if not i % 1024 or not j % 1024:
                _check()
            if indices[i] < old[j]:
                i += 1
            elif indices[i] > old[j]:
                j += 1
            elif points[i] is previous._points[j]:
                dest, src = i, j
                while i < len(points) and j < len(old) and points[i] is previous._points[j]:
                    if not i % 1024:
                        _check()
                    i += 1
                    j += 1
                copies.append((src, dest, i-dest))
            else:
                i += 1
                j += 1
    cursor = 0
    for _, start, count in copies:
        if cursor < start:
            writes.append((cursor, start-cursor))
        cursor = start+count
    if cursor < len(points):
        writes.append((cursor, len(points)-cursor))
    _check()
    return CurveBuffer(name, handle, origin, fmt, tuple(runs), tuple(copies), tuple(writes),
                       points, indices, plan._token, previous.nbytes if copies else 0, curve.points)


@dataclass(frozen=True, slots=True, eq=False)
class RenderPlan:
    """Only uploads carry new geometry. Local references never form a history chain."""
    reset: bool
    uploads: MappingProxyType
    release: tuple
    writes: tuple[Draw, ...]
    remove: tuple
    order: tuple | None
    repaint: PlotRepaint | None
    camera: SceneView | None
    selected: tuple
    image: ImageUpdate | None
    view_changed: bool
    _resources: MappingProxyType = field(repr=False)
    _draws: MappingProxyType = field(repr=False)
    _next: int = field(repr=False)
    _owner: object = field(repr=False)
    _layout: object = field(repr=False)
    _frame: object = field(repr=False)
    _projection_changed: bool = field(repr=False)
    _drawings: bool = field(repr=False)
    _base: object = field(default=None, repr=False)
    _token: object = field(default_factory=object, repr=False)

    @property
    def changed(self):
        p = self.repaint
        return bool(self.reset or self.writes or self.remove or self.order is not None
                    or self.view_changed or (p and (p.background or p.grid or p.axes
                                                   or p.curve_damage or p.overlay_damage)))

    @property
    def draws(self):
        """Complete ordered local state, useful for non-retained output."""
        return self._draws

    def resource(self, handle):
        return self._resources[handle]

    def curve_buffer(self, name, *, previous=None, origin=None, format=None):
        """Plan a retained source-coordinate buffer. The host applies the axis transform."""
        return _curve_buffer(self, name, previous, origin, format)

    def write_curve(self, handle, destination, *, offset=0, format="f"):
        """Pack a new curve directly into adapter storage. Return (first vertex, count) runs."""
        path = self.uploads[handle]
        if type(path) is not tuple:
            raise TypeError("Expected a newly uploaded plot curve.")
        if format not in ("f", "d"):
            raise ValueError("Expected f32 or f64 vertex components.")
        vertex = _VERTICES[format]
        if type(offset) is not int or offset < 0 or offset % (vertex.size // 2):
            raise ValueError("Expected a component-aligned byte offset.")
        with memoryview(destination).cast("B") as target:
            if target.readonly:
                raise TypeError("Expected a writable buffer.")
            if offset + len(path) * vertex.size > target.nbytes:
                raise BufferError("Reserve one vertex per path entry, including separators.")
            runs = []
            start = count = 0
            pack = vertex.pack_into
            if 0 < len(path) <= 1024 and None not in path:
                # Short motion paths are continuous. Keep struct's checked
                # f32 conversion and write directly to the host buffer.
                _check()
                for x, y in path:
                    pack(target, offset, x, y)
                    offset += vertex.size
                _check()
                if (metrics := _counters()) is not None:
                    metrics.vertex_bytes_written += len(path) * vertex.size
                return ((0, len(path)),)
            for i, point in enumerate(path):
                if not i % 1024:
                    _check()
                if point is None:
                    if start < count:
                        runs.append((start, count - start))
                        start = count
                    continue
                pack(target, offset, point[0], point[1])
                offset += vertex.size
                count += 1
            if start < count:
                runs.append((start, count - start))
            _check()
            if (metrics := _counters()) is not None:
                metrics.vertex_bytes_written += count * vertex.size
            return tuple(runs)

    @property
    def passes(self):
        """Ordered work for independent retained layers. Empty frames require no submission."""
        if not self.changed:
            return ()
        p = self.repaint
        dirty = {d.key[0] for d in self.writes}
        dirty.update(k[0] for k in self.remove)
        work = []
        if self.uploads:
            work.append("upload")
        if self.reset or (p and p.background) or (self._projection_changed and not p):
            work.append("background")
        if p and p.grid:
            work.append("grid")
        if p and p.axes:
            work.append("axes")
        if self.image is not None and self.view_changed:
            work.append("image")
        if "curve" in dirty or (p and p.curve_damage):
            work.append("curves")
        if "batch" in dirty or (self.view_changed and type(self._frame) is SceneFrame):
            work.append("instances")
        if ("graphic" in dirty or (self.order is not None or self._projection_changed or self.view_changed)
                and self._drawings):
            work.append("drawings")
        if p and p.overlay_damage:
            work.append("overlay")
        work.append("compose")
        if self.release:
            work.append("release")
        return tuple(work)


def prepare(space, previous, frame, overlay, styles, hidden, camera, preview, image):
    if previous is not None and (type(previous) is not RenderPlan or previous._owner is not space._owner):
        raise ValueError("Expected the last presentation of this workspace.")
    if type(preview) is not bool:
        raise TypeError("Expected a boolean preview flag.")
    if frame is not None and type(frame) is not (PlotFrame if space.dimensions == 2 else SceneFrame):
        raise TypeError("Incompatible frame dimension.")
    if camera is not None and (type(camera) is not SceneView or space.dimensions != 3):
        raise TypeError("Expected a 3D camera.")
    if image is not None and (space.dimensions != 2 or type(image) is not ImageLayer):
        raise TypeError("Expected a 2D image layer.")
    if type(frame) is not PlotFrame and overlay is not None:
        raise ValueError("Overlays require a plot frame.")
    # Only workspace-controlled styles have a trustworthy change token.
    managed = (styles is not None and styles is getattr(space, "_styles", None)
               and hidden is getattr(space, "_hidden", None))
    layout = space._layout if managed or (styles is None and type(hidden) is tuple and not hidden) else None
    if (previous is not None and layout is not None and previous._layout is layout
            and frame is previous._frame and previous.image is None and image is None):
        repaint = (frame.repaint(previous.repaint, overlay=overlay, preview=preview)
                   if type(frame) is PlotFrame else None)
        return RenderPlan(False, _EMPTY, (), (), (), None, repaint, camera, previous.selected,
                          None, camera != previous.camera, previous._resources, previous.draws,
                          previous._next, space._owner, layout, frame, False, previous._drawings,
                          previous._token, previous._token)
    styles = {} if styles is None else dict(styles)
    hidden = frozenset(hidden)
    if type(frame) is not PlotFrame and (styles or hidden):
        raise ValueError("Curve options require a plot frame.")

    old = previous._resources if previous else {}
    before = previous.draws if previous else {}
    next_id = previous._next if previous else 1
    # Strong references in the old and new maps prevent object ID recycling.
    handles = {id(value): k for k, value in old.items()}
    resources, uploads, draws = {}, {}, {}

    def add(data, key, mode, **options):
        nonlocal next_id
        handle = handles.get(id(data))
        if handle is None:
            handle = handles[id(data)] = next_id
            next_id += 1
            uploads[handle] = data
        resources[handle] = data
        draws[key] = Draw(key, handle, mode, **options)

    repaint, selected = None, ()
    if type(frame) is PlotFrame:
        if space.revision is not None and space.revision != frame.window.revision:
            raise ValueError("The plot belongs to a different source revision.")
        if (not hidden.issubset(frame.window.curves) or not styles.keys() <= frame.window.curves.keys()
                or any(type(value) is not Style for value in styles.values())):
            raise ValueError("Invalid curve name or style.")
        repaint = frame.repaint(previous.repaint if previous else None, overlay=overlay, preview=preview)
        for name, points in frame.paths.items():
            if name not in hidden:
                add(points, ("curve", name), frame.mode, style=styles[name] if name in styles else Style())
    elif type(frame) is SceneFrame:
        selected = frame.selected
        for i, draw in enumerate(frame.draws):
            if not i % 256:
                _check()
            add(draw.batch, ("batch", i), draw.detail)
    graphics = space.visible()
    for graphic in graphics:
        add(graphic.geometry, ("graphic", graphic.key), graphic.geometry.kind,
            transform=graphic.transform, style=graphic.style, label=graphic.label,
            selected=graphic.key in space.selection)
    order = tuple(draws)
    changed = (not previous or camera != previous.camera or selected != previous.selected
               or (repaint is None) != (previous.repaint is None)
               or (image is None) != (previous.image is None))
    update = None
    if image is not None:
        array = image.array
        if space.revision is not None and any(r != space.revision for r in array.revisions):
            raise ValueError("Image source does not match the workspace revision.")
        base = previous.image.delta.cursor if previous and previous.image else None
        if base is not None and base._owner is not array._identity:
            base = None
        delta = array.read_delta(image.region, previous=base)
        update = ImageUpdate(array.dtype, array.byte_order, delta)
        changed = changed or delta.cursor is not base
    prior = previous.repaint if previous else None
    projection = ((prior is None) != (repaint is None)
                  or bool(prior and repaint and (prior.frame.viewport != frame.viewport
                          or prior.frame.scale != frame.scale or prior.frame.bounds != frame.bounds)))
    return RenderPlan(previous is None, MappingProxyType(uploads),
                      tuple(k for k in old if k not in resources),
                      tuple(d for k, d in draws.items() if d != before.get(k)),
                      tuple(k for k in before if k not in draws),
                      order if previous is None or order != tuple(before) else None,
                      repaint, camera, selected, update, changed, MappingProxyType(resources),
                      MappingProxyType(draws), next_id, space._owner, layout, frame, projection, bool(graphics),
                      previous._token if previous else None,
                      previous._token if previous and frame is previous._frame else object())
