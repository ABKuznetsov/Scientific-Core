"""Exact, host-defined array labels. Comparing a declaration never reads data."""
from dataclasses import dataclass, field

from ..identity import RevisionRef


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Exact coordinate vectors and optional cell arrays. A set mask byte means missing."""
    coordinates: tuple[RevisionRef, ...]
    missing: RevisionRef | None = field(default=None, kw_only=True)
    uncertainty: RevisionRef | None = field(default=None, kw_only=True)
    unknown: RevisionRef | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if (type(self.coordinates) is not tuple or not 1 <= len(self.coordinates) <= 32
                or any(type(r) is not RevisionRef for r in self.coordinates)
                or any(r is not None and type(r) is not RevisionRef
                       for r in (self.missing, self.uncertainty, self.unknown))):
            raise TypeError("Expected exact grid revisions.")
        if self.unknown is not None and self.uncertainty is None:
            raise ValueError("An unknown mask requires an uncertainty array.")

    @property
    def references(self):
        return self.coordinates + tuple(r for r in (self.missing, self.uncertainty, self.unknown)
                                        if r is not None)


def _label(value):
    if type(value) is not str or not value.strip():
        raise ValueError("Expected a nonempty scientific identifier.")


@dataclass(frozen=True, slots=True)
class ScientificAxis:
    quantity: str
    unit: str
    direction: int
    scale: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _label(self.quantity)
        _label(self.unit)
        if self.scale is not None:
            _label(self.scale)
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("Expected an increasing (+1) or decreasing (-1) axis.")


@dataclass(frozen=True, slots=True)
class ScientificDataDescriptor:
    quantity: str
    unit: str
    axes: tuple[ScientificAxis, ...]
    coordinate_system: str | None = None
    scale: str | None = field(default=None, kw_only=True)
    uncertainty: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _label(self.quantity)
        _label(self.unit)
        for label in (self.coordinate_system, self.scale, self.uncertainty):
            if label is not None:
                _label(label)
        if type(self.axes) is not tuple or not 1 <= len(self.axes) <= 32 or any(
                type(axis) is not ScientificAxis for axis in self.axes):
            raise ValueError("Expected one scientific axis per dimension.")


@dataclass(frozen=True, slots=True)
class ArrayIssue:
    index: int
    axis: int | None
    field: str
    expected: object
    actual: object
    role: str | None = None
    direction: str | None = None


class ArrayMismatch(ValueError):
    """First conflict and all available structured differences, without payload bytes."""
    def __init__(self, index, axis, field, *, issues=()):
        self.index, self.axis, self.field = index, axis, field
        self.issues = issues
        position = f"source {index}" if axis is None else f"source {index}, axis {axis}"
        super().__init__(f"Incompatible {field} at {position}.")


def _require(issues):
    if issues:
        first = issues[0]
        raise ArrayMismatch(first.index, first.axis, first.field, issues=tuple(issues))


def _differences(first, other, index, *, shape=None, actual_shape=None,
                 role=None, direction=None, require_labels=False):
    def issue(axis, name, expected, actual):
        return ArrayIssue(index, axis, name, expected, actual, role, direction)

    if shape is not None and shape != actual_shape:
        yield issue(None, "shape", shape, actual_shape)
    if first is None or other is None:
        if first is not other or require_labels:
            yield issue(None, "semantics", first, other)
        return
    for name in ("quantity", "unit", "coordinate_system", "scale", "uncertainty"):
        expected, actual = getattr(first, name), getattr(other, name)
        if expected != actual:
            yield issue(None, name, expected, actual)
    if len(first.axes) != len(other.axes):
        yield issue(None, "rank", len(first.axes), len(other.axes))
    for i, (a, b) in enumerate(zip(first.axes, other.axes)):
        for name in ("quantity", "unit", "direction", "scale"):
            expected, actual = getattr(a, name), getattr(b, name)
            if expected != actual:
                yield issue(i, name, expected, actual)


def _compatible(first, other, index):
    _require(tuple(_differences(first, other, index)))


def _port_issues(ports, bindings, revisions, catalog, direction):
    from .virtual import ArrayCatalog
    from ..revisions import ExternalSnapshot
    required = {p.role: p for p in ports if p.semantics is not None or p.shape is not None}
    if not required:
        return
    for index, binding in enumerate(bindings):
        port = required.get(binding.role)
        if port is None:
            continue
        try:
            if not isinstance(catalog, ArrayCatalog):
                raise KeyError
            source = catalog.source(binding.ref)
            snapshot = revisions.get(binding.ref).snapshot
            if type(snapshot) is not ExternalSnapshot or source.descriptor.content != snapshot.content:
                raise KeyError
        except KeyError:
            yield ArrayIssue(index, None, "declaration", "bound_array", None, port.role, direction)
            continue
        yield from _differences(port.semantics, source.semantics if port.semantics is not None else None,
                                index, shape=port.shape, actual_shape=source.descriptor.shape,
                                role=port.role, direction=direction)
