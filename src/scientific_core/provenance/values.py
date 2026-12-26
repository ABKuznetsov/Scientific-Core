"""Compact, explicit dependencies between regions of immutable array revisions."""
from collections import deque
from dataclasses import dataclass, field
from math import prod
from sys import maxsize
from typing import TYPE_CHECKING

from ..identity import RevisionRef
from ..revisions import ExternalSnapshot

if TYPE_CHECKING:
    from . import ProvenanceRecord


@dataclass(frozen=True, slots=True)
class IndexRegion:
    """A nonempty Cartesian product of increasing, half-open index ranges."""
    shape: tuple[int, ...]
    ranges: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if (type(self.shape) is not tuple or not 1 <= len(self.shape) <= 32
                or any(type(n) is not int or not 1 <= n <= maxsize for n in self.shape)
                or prod(self.shape) > maxsize or type(self.ranges) is not tuple
                or len(self.ranges) != len(self.shape)):
            raise ValueError("Invalid source shape or region rank.")
        for n, axis in zip(self.shape, self.ranges):
            if (type(axis) is not tuple or len(axis) != 3 or any(type(i) is not int for i in axis)
                    or not 0 <= axis[0] < axis[1] <= n or not 1 <= axis[2] <= maxsize):
                raise ValueError("Invalid array region.")

    @classmethod
    def select(cls, shape, selection=None):
        """Use an integer or a positive-step slice on each axis. Omit for the whole array."""
        from ..data.arrays import _axis
        if type(shape) is not tuple or any(type(n) is not int for n in shape):
            raise TypeError("Expected a tuple of extents.")
        if selection is None:
            selection = (slice(None),) * len(shape)
        if type(selection) is not tuple or len(selection) != len(shape):
            raise ValueError("Expected one index or slice per axis.")
        axes = []
        for n, value in zip(shape, selection):
            if type(value) is int:
                value = slice(value, value + 1)
            r = _axis(n, value)
            axes.append((r.start, r.stop, r.step))
        return cls(shape, tuple(axes))

    @property
    def slices(self):
        return tuple(slice(*axis) for axis in self.ranges)

    @property
    def extents(self):
        return tuple(len(range(*axis)) for axis in self.ranges)

    def within(self, other):
        if self.shape != other.shape:
            return False
        for axis, outer in zip(self.ranges, other.ranges):
            inner, allowed = range(*axis), range(*outer)
            if (inner[0] not in allowed or inner[-1] not in allowed
                    or len(inner) > 1 and inner.step % allowed.step):
                return False
        return True

    def _overlap(self, dense):
        """Clip an arbitrary query to a dense box without enumerating its elements."""
        if self.shape != dense.shape:
            raise ValueError("Conflicting shape for one revision.")
        parts = []
        for (start, stop, step), (lo, hi, _) in zip(self.ranges, dense.ranges):
            first = start + max(0, (lo - start + step - 1) // step) * step
            if first >= min(hi, stop):
                return None
            parts.append((first, min(hi, stop), step))
        return IndexRegion(self.shape, tuple(parts))


@dataclass(frozen=True, slots=True)
class ValueMap:
    """Binding indices in one run. axes[i] is the input axis of output axis i."""
    output: int
    input: int
    target: IndexRegion
    source: IndexRegion
    mode: str = field(default="point", kw_only=True)
    axes: tuple[int, ...] = field(default=(), kw_only=True)
    reverse: tuple[int, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.output, self.input)):
            raise ValueError("Expected nonnegative binding indices.")
        if type(self.target) is not IndexRegion or type(self.source) is not IndexRegion:
            raise TypeError("Expected index regions.")
        if any(step != 1 for _, _, step in self.target.ranges):
            raise ValueError("Each output tile must be dense.")
        if (type(self.mode) is not str or self.mode not in ("point", "region")
                or any(type(a) is not tuple or any(type(i) is not int for i in a)
                       for a in (self.axes, self.reverse))):
            raise ValueError("Invalid value mapping.")
        if self.mode == "region":
            if self.axes or self.reverse:
                raise ValueError("A region dependency has no axis correspondence.")
            return
        rank = len(self.target.shape)
        order = self.axes or tuple(range(rank))
        if (len(self.source.shape) != rank or sorted(order) != list(range(rank))
                or len(set(self.reverse)) != len(self.reverse) or not set(self.reverse) <= set(order)):
            raise ValueError("Invalid point mapping axes.")
        sizes = self.source.extents
        if self.target.extents != tuple(sizes[i] for i in order):
            raise ValueError("Point mapping requires matching axis lengths.")

    def _project(self, part):
        if self.mode == "region":
            return self.source
        result = [None] * len(self.source.shape)
        for i, (start, stop, stride) in enumerate(part.ranges):
            j = self.axes[i] if self.axes else i
            positions = range(*self.source.ranges[j])
            offset = start - self.target.ranges[i][0]
            count = len(range(start, stop, stride))
            last = offset + (count - 1) * stride
            if i in self.reverse:
                offset, last = len(positions) - 1 - last, len(positions) - 1 - offset
            result[j] = (positions[offset], positions[last] + 1, stride * positions.step if count > 1 else 1)
        return IndexRegion(self.source.shape, tuple(result))


def _validate_maps(run):
    if type(run.value_maps) is not tuple or any(type(m) is not ValueMap for m in run.value_maps):
        raise TypeError("Expected immutable value mappings.")
    shapes = {}
    for m in run.value_maps:
        if m.output >= len(run.outputs) or m.input >= len(run.inputs):
            raise ValueError("Value mapping names a missing binding.")
        for binding, shape in ((run.outputs[m.output], m.target.shape), (run.inputs[m.input], m.source.shape)):
            if shapes.setdefault(binding.ref, shape) != shape:
                raise ValueError("Conflicting array shapes for one revision.")
    return shapes


def validate_layouts(run, resolve, resolver=None):
    """Check declared addresses against actual bound objects, without touching payloads."""
    if not run.value_maps:
        return
    from ..data import ArrayCatalog
    for ref, shape in _validate_maps(run).items():
        snapshot = resolve(ref).snapshot
        if (type(snapshot) is not ExternalSnapshot or not snapshot.content.size
                or snapshot.content.size % prod(shape)):
            raise ValueError("Mapping requires a compatible external array.")
        if isinstance(resolver, ArrayCatalog):
            try:
                desc = resolver.source(ref).descriptor
            except KeyError:
                raise ValueError("Missing mapped array declaration.") from None
            if desc.content != snapshot.content or desc.shape != shape:
                raise ValueError("Value mapping conflicts with array declaration.")


@dataclass(frozen=True, slots=True)
class ValueDependency:
    ref: RevisionRef
    region: IndexRegion | None
    precision: str
    input: int | None


@dataclass(frozen=True, slots=True)
class ValueOrigin:
    ref: RevisionRef
    region: IndexRegion | None
    run: "ProvenanceRecord | None"
    dependencies: tuple[ValueDependency, ...]


def _covered(region, parts, limit):
    """Subtract mapped tiles in query-index space, never allocating a per-cell mask."""
    if not parts:
        return False
    bounds = tuple((0, n) for n in region.extents)
    remaining = [bounds]
    for _, part in parts:
        tile = []
        for (start, _, stride), (a, b, step) in zip(region.ranges, part.ranges):
            lo = (a - start) // stride
            tile.append((lo, lo + len(range(a, b, step))))
        next_boxes = []
        for box in remaining:
            if any(d <= a or c >= b for (a, b), (c, d) in zip(box, tile)):
                next_boxes.append(box)
                continue
            clipped = list(box)
            for i, ((a, b), (c, d)) in enumerate(zip(box, tile)):
                if a < c:
                    clipped[i] = a, c
                    next_boxes.append(tuple(clipped))
                if b > d:
                    clipped[i] = d, b
                    next_boxes.append(tuple(clipped))
                clipped[i] = max(a, c), min(b, d)
            if len(next_boxes) > limit:
                raise ValueError("Value trace exceeds the coverage limit.")
        if not next_boxes:
            return True
        remaining = next_boxes
    return False


def _dependencies(run, ref, region, limit):
    output = next(i for i, b in enumerate(run.outputs) if b.ref == ref)
    matched = {}
    count = 0
    if region is not None:
        for m in run.value_maps:
            if m.output == output and (part := region._overlap(m.target)) is not None:
                count += 1
                if count > limit:
                    raise ValueError("Value trace exceeds the dependency limit.")
                matched.setdefault(m.input, []).append((m, part))
    for i, binding in enumerate(run.inputs):
        parts = matched.get(i, ())
        for mapping, part in parts:
            yield ValueDependency(binding.ref, mapping._project(part), mapping.mode, i)
        # A partial map is no proof of independence for the remainder.
        if not _covered(region, parts, limit):
            yield ValueDependency(binding.ref, None, "object", i)


def trace_value(app, ref, selection, authorize, max_nodes):
    """Breadth-first walk. Never infer identity from shape, labels or equal bytes."""
    from ..transport.disk import _checkpoint
    from ..data import ArrayCatalog
    if type(ref) is not RevisionRef or not callable(authorize):
        raise TypeError("Expected a revision and a host authorization check.")
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("Expected a positive trace limit.")

    def check(key):
        _checkpoint()
        if authorize(key) is not True:
            raise PermissionError("Array history access denied.")
        with app.lifecycle._guard():
            pass

    check(ref)
    store = app.store
    shape = store.provenance._array_shapes.get(ref)
    resolver = app.runtime.resolver
    if isinstance(resolver, ArrayCatalog) and ref in resolver._sources:
        shape = app.array_source(ref).descriptor.shape
    if shape is None and selection is not None:
        raise ValueError("A cell or range requires an array declaration.")
    region = IndexRegion.select(shape, selection) if shape and (selection is not None or all(shape)) else None
    pending = deque([(ref, region)])
    seen = set(pending)
    result = []
    checked = set()
    edges = 0
    while pending:
        key, part = pending.popleft()
        check(key)
        revision = store.revisions.get(key)
        try:
            run = store.provenance.producer(key)
        except KeyError:
            run = None
        if run is None:
            links = (ValueDependency(parent, None, "object", None) for parent in revision.parents)
        else:
            # A returned record names all bindings, including sibling outputs.
            for binding in run.inputs + run.outputs:
                check(binding.ref)
                checked.add(binding.ref)
            validate_layouts(run, store.revisions.get, app.runtime.resolver)
            links = _dependencies(run, key, part, max_nodes - edges)
        dependencies = []
        for link in links:
            edges += 1
            if edges > max_nodes:
                raise ValueError("Value trace exceeds the dependency limit.")
            child = link.ref, link.region
            if child not in seen:
                if len(seen) >= max_nodes:
                    raise ValueError("Value trace exceeds the node limit.")
                pending.append(child)
                seen.add(child)
            dependencies.append(link)
        result.append(ValueOrigin(key, part, run, tuple(dependencies)))
    for key in checked | {node.ref for node in result}:
        check(key)
    return tuple(result)
