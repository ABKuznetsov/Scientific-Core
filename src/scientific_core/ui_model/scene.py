"""Reusable batches for translated, uniformly scaled 3D instances."""
from dataclasses import dataclass
from collections.abc import Sequence
from math import hypot, isfinite
from struct import Struct

from ..data.series import _check, _number
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from .descriptors import ComponentDescriptor, ComponentPort, PropertySpec
from .plots import _ports


def scene_component(data, selection=None):
    return ComponentDescriptor("core.scene", 1, description="Instanced 3D geometry",
        properties=(PropertySpec("detail", "str", "auto", choices=("auto", "low", "medium", "high")),),
        inputs=_ports(data, selection), events=(ComponentPort("picked", "event"),))


def _valid_id(key):
    return type(key) is int or (type(key) is str and bool(key))


@dataclass(frozen=True, slots=True)
class SceneView:
    """Physical scale and clipping planes, with an optional host camera identifier."""
    pixels_per_unit: int | float
    planes: tuple = ()
    selected: tuple = ()
    camera_id: int | str | None = None

    def __post_init__(self):
        if not _number(self.pixels_per_unit) or self.pixels_per_unit <= 0:
            raise ValueError("Invalid camera scale.")
        if self.camera_id is not None and not _valid_id(self.camera_id):
            raise ValueError("Invalid camera identifier.")
        planes = tuple(tuple(p) for p in self.planes)
        if any(len(p) != 4 or not all(_number(c) for c in p) or not any(p[:3]) for p in planes):
            raise ValueError("Expected finite clipping planes with nonzero normals.")
        selected = tuple(self.selected)
        if not all(_valid_id(k) for k in selected) or len(set(selected)) != len(selected):
            raise ValueError("Expected distinct selection IDs.")
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "selected", selected)


@dataclass(frozen=True, slots=True)
class SceneInstance:
    """A distinct occurrence of a host-defined template inside its bounding sphere."""
    key: str | int
    source: str | int
    geometry: str
    material: str
    center: tuple
    radius: int | float
    linear: tuple | None = None

    def __post_init__(self):
        if not _valid_id(self.key) or not _valid_id(self.source):
            raise ValueError("Invalid occurrence or source ID.")
        _check_identifier(self.geometry, "Geometry")
        _check_identifier(self.material, "Material")
        if (type(self.center) is not tuple or len(self.center) != 3 or
                not all(_number(v) for v in self.center) or not _number(self.radius) or self.radius <= 0):
            raise ValueError("Invalid instance bounds.")
        if self.linear is not None and (type(self.linear) is not tuple or len(self.linear) != 9
                                        or not all(_number(v) for v in self.linear)):
            raise ValueError("Expected a finite row-major 3 by 3 transform.")


_RECORD = Struct("<4d")
_LINEAR = Struct("<9d")


@dataclass(frozen=True, slots=True)
class InstanceBatch:
    geometry: str
    material: str
    instances: Sequence[SceneInstance]
    buffer: bytes
    lower: tuple
    upper: tuple
    max_radius: float
    linear_buffer: bytes | None = None


@dataclass(frozen=True, slots=True)
class SceneDraw:
    batch: InstanceBatch
    detail: str


@dataclass(frozen=True, slots=True)
class SceneFrame:
    draws: Sequence[SceneDraw]
    selected: tuple[SceneInstance, ...]
    visible_count: int

    def pick(self, draw, instance):
        """Map indices supplied by the renderer back to this frame's exact occurrence."""
        if type(draw) is not int or type(instance) is not int or draw < 0 or instance < 0:
            raise IndexError("Invalid draw or instance index.")
        return self.draws[draw].batch.instances[instance]


def _batch(group, items):
    lower, upper = [float("inf")] * 3, [-float("inf")] * 3
    data = bytearray(len(items) * _RECORD.size)
    matrices = bytearray(len(items) * _LINEAR.size) if any(v.linear is not None for v in items) else None
    radius = 0
    for i, item in enumerate(items):
        if i % 1024 == 0:
            _check()
        _RECORD.pack_into(data, i * _RECORD.size, *item.center, item.radius)
        if matrices is not None:
            r = item.radius
            matrix = item.linear or (r, 0, 0, 0, r, 0, 0, 0, r)
            _LINEAR.pack_into(matrices, i * _LINEAR.size, *matrix)
        bound = item.radius if item.linear is None else max(item.radius, hypot(*item.linear))
        radius = max(radius, bound)
        for k, position in enumerate(item.center):
            lower[k] = min(lower[k], position - bound)
            upper[k] = max(upper[k], position + bound)
    if not all(isfinite(x) for x in lower + upper):
        raise ValueError("Instance coordinates exceed display precision.")
    return InstanceBatch(*group, tuple(items), bytes(data), tuple(lower), tuple(upper), radius,
                         None if matrices is None else bytes(matrices))


def _outside(batch, plane):
    # The corner maximizing the plane equation lies outside, so every point does.
    return plane[3] + sum(c * (batch.upper[i] if c > 0 else batch.lower[i])
                          for i, c in enumerate(plane[:3])) < 0


@dataclass(frozen=True, slots=True)
class _Branch:
    lower: tuple
    upper: tuple
    left: object
    right: object


def _branch(left, right):
    return _Branch(tuple(map(min, left.lower, right.lower)), tuple(map(max, left.upper, right.upper)),
                   left, right)


def _partition(group, items, size, locations, path=()):
    _check()
    if len(items) <= size:
        for i, item in enumerate(items):
            locations[item.key] = (group, path, i)
        return _batch(group, items)
    # Split the widest axis at a batch boundary. Retain dense leaves for GPU adapters.
    def extent(axis):
        return max(v.center[axis] for v in items) - min(v.center[axis] for v in items)
    axis = max(range(3), key=extent)
    items.sort(key=lambda v: v.center[axis])
    middle = ((len(items) + size - 1) // size // 2) * size
    return _branch(_partition(group, items[:middle], size, locations, path + (0,)),
                   _partition(group, items[middle:], size, locations, path + (1,)))


def _visible(node, planes):
    _check()
    if any(_outside(node, plane) for plane in planes):
        return
    if isinstance(node, InstanceBatch):
        yield node
    else:
        yield from _visible(node.left, planes)
        yield from _visible(node.right, planes)


def _updated(node, changes):
    if not changes:
        return node
    if isinstance(node, InstanceBatch):
        items = list(node.instances)
        for index, value in changes.items():
            items[index] = value
        return _batch((node.geometry, node.material), items)
    return _branch(_updated(node.left, changes.get(0)), _updated(node.right, changes.get(1)))


class SceneModel:
    """Spatially partitioned immutable batches. Old frames retain their original buffers."""

    @classmethod
    def from_buffers(cls, records, sources, *, geometry, material, batch_size=1024, detail="auto"):
        """Snapshot flat native (x,y,z,radius) records and uint64 sources. Keys are row numbers."""
        from .packed_scene import PackedItems
        model = cls((), batch_size=batch_size, detail=detail)
        items = PackedItems(records, sources, (geometry, material), batch_size)
        model._items = items
        if items.root is not None:
            model._roots[items.group] = items.root
        return model

    def __init__(self, instances, *, batch_size=1024, detail="auto"):
        if type(batch_size) is not int or batch_size < 1 or detail not in ("auto", "low", "medium", "high"):
            raise ValueError("Invalid batch size or detail.")
        self._detail = detail
        self._generation = 0
        self._batch_size = batch_size
        self._items = {}
        self._locations = {}
        groups = {}
        for i, item in enumerate(instances):
            if i % 1024 == 0:
                _check()
            if type(item) is not SceneInstance or item.key in self._items:
                raise ValueError("Expected distinct scene occurrences.")
            self._items[item.key] = item
            group = (item.geometry, item.material)
            groups.setdefault(group, []).append(item)
        self._roots = {group: _partition(group, items, batch_size, self._locations)
                       for group, items in groups.items()}
        _check()

    def update(self, replacements):
        """Replace existing occurrences atomically. Regroup only when a template changes."""
        if self._items is None:
            raise ScopeClosed("Scene is closed.")
        if not isinstance(self._items, dict):
            count = self._items.update(replacements)
            if count:
                self._roots[self._items.group] = self._items.root
                self._generation += 1
            return count
        changed, edits, leaves, regroup = {}, {}, set(), set()
        for item in replacements:
            if type(item) is not SceneInstance or item.key in changed:
                raise ValueError("Expected distinct existing scene occurrences.")
            group, path, index = self._locations[item.key]
            if group != (item.geometry, item.material):
                regroup.update((group, (item.geometry, item.material)))
            changed[item.key] = item
            leaves.add((group, path))
            node = edits.setdefault(group, {})
            for direction in path:
                node = node.setdefault(direction, {})
            node[index] = item
        roots = {group: _updated(self._roots[group], changes) for group, changes in edits.items()
                 if group not in regroup}
        count = sum(group not in regroup for group, path in leaves)
        locations = {}
        if regroup:
            groups = {}
            for key, old in self._items.items():
                value = changed.get(key, old)
                group = value.geometry, value.material
                if group in regroup:
                    groups.setdefault(group, []).append(value)
            for group, items in groups.items():
                roots[group] = _partition(group, items, self._batch_size, locations)
                count += (len(items) + self._batch_size - 1) // self._batch_size
        _check()
        for group in regroup - roots.keys():
            del self._roots[group]
        self._locations.update(locations)
        self._roots.update(roots)
        self._items.update(changed)
        if changed:
            self._generation += 1
        return count

    @classmethod
    def from_component(cls, node, instances, *, batch_size=1024):
        if node.descriptor.type_id != "core.scene" or node.descriptor.version != 1:
            raise ValueError("Expected a planned core.scene v1 component.")
        return cls(instances, batch_size=batch_size, **dict(node.properties))

    def frame(self, *, pixels_per_unit, planes=(), moving=False, selected=()):
        """Clip against host planes ax+by+cz+d >= 0. Scale is in physical pixels."""
        if self._items is None:
            raise ScopeClosed("Scene is closed.")
        if type(moving) is not bool:
            raise ValueError("Invalid motion flag.")
        view = SceneView(pixels_per_unit, planes, selected)
        draws, count = [], 0
        for batch in (leaf for root in self._roots.values() for leaf in _visible(root, view.planes)):
            detail = self._detail
            if detail == "auto":
                radius = batch.max_radius * pixels_per_unit
                detail = "low" if moving or radius < 3 else "medium" if radius < 12 else "high"
            draws.append(SceneDraw(batch, detail))
            count += len(batch.instances)
        _check()
        return SceneFrame(tuple(draws), tuple(self._items[k] for k in view.selected), count)

    def close(self):
        self._items = None
        self._roots.clear()
        self._locations.clear()
