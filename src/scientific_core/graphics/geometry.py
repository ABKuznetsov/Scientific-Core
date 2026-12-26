"""Immutable local coordinates. Only vertex edits replace geometry buffers."""
from dataclasses import dataclass, replace
from math import cos, isfinite, sin
from re import fullmatch

from ..identity.keys import _check_identifier
from ..data.series import _check, _number


def _vector(values, dimensions):
    point = tuple(values)
    if len(point) != dimensions or not all(_number(v) for v in point):
        raise ValueError("Expected finite coordinates in the workspace dimension.")
    return point


def _dimension(n):
    if type(n) is not int or n not in (2, 3):
        raise ValueError("Expected two or three dimensions.")
    return n


@dataclass(frozen=True, slots=True)
class Transform:
    """Row-major affine matrix [linear | translation], applied to column vectors."""
    rows: tuple

    def __post_init__(self):
        rows = tuple(self.rows)
        n = _dimension(len(rows))
        object.__setattr__(self, "rows", tuple(_vector(r, n + 1) for r in rows))

    @classmethod
    def identity(cls, dimensions):
        axes = range(_dimension(dimensions))
        return cls(tuple(tuple(int(i == j) for j in axes) + (0,) for i in axes))

    def apply(self, point):
        coords = _vector(point, len(self.rows))
        return _vector((sum(a*b for a, b in zip(row, coords)) + row[-1]
                        for row in self.rows), len(self.rows))

    def then(self, other):
        """Apply self first, then other in world coordinates."""
        n = len(self.rows)
        if type(other) is not Transform or len(other.rows) != n:
            raise ValueError("Incompatible transforms.")
        columns = tuple(zip(*self.rows, (0,) * n + (1,)))
        return Transform(tuple(tuple(sum(a*b for a, b in zip(row, col))
                                     for col in columns) for row in other.rows))

    def translate(self, offset):
        delta = _vector(offset, len(self.rows))
        return Transform(tuple(row[:-1] + (row[-1] + d,) for row, d in zip(self.rows, delta)))

    def scale(self, factor):
        if not _number(factor) or not factor:
            raise ValueError("Expected a finite nonzero scale.")
        return Transform(tuple(tuple(v * factor for v in row) for row in self.rows))

    def rotate(self, radians, *, plane=(0, 1)):
        """Rotate about the origin in an ordered pair of world axes."""
        i, j = plane
        n = len(self.rows)
        if (type(i) is not int or type(j) is not int or i == j or i not in range(n)
                or j not in range(n) or not _number(radians)):
            raise ValueError("Invalid rotation plane or angle.")
        c, s = cos(radians), sin(radians)
        rows = list(self.rows)
        a, b = rows[i], rows[j]
        rows[i] = tuple(c*x - s*y for x, y in zip(a, b))
        rows[j] = tuple(s*x + c*y for x, y in zip(a, b))
        return Transform(tuple(rows))


@dataclass(frozen=True, slots=True)
class Geometry:
    """Flat primitives or an indexed triangle mesh. Positions are local to the object."""
    kind: str
    vertices: tuple
    triangles: tuple = ()

    def __post_init__(self):
        minima = {"point": 1, "line": 2, "polyline": 2, "polygon": 3, "mesh": 3, "text": 1}
        points = tuple(tuple(p) for p in self.vertices)
        if type(self.kind) is not str or self.kind not in minima or len(points) < minima[self.kind]:
            raise ValueError("Invalid primitive or insufficient vertices.")
        if self.kind in ("point", "line", "text") and len(points) != minima[self.kind]:
            raise ValueError("Invalid vertex count.")
        n = _dimension(len(points[0]))
        for i, point in enumerate(points):
            if i % 1024 == 0:
                _check()
            _vector(point, n)
        triangles = tuple(tuple(face) for face in self.triangles)
        if (self.kind == "mesh") != bool(triangles):
            raise ValueError("Only a mesh requires triangle indices.")
        for i, face in enumerate(triangles):
            if i % 1024 == 0:
                _check()
            if (len(face) != 3 or any(type(j) is not int or not 0 <= j < len(points) for j in face)
                    or len(set(face)) != 3):
                raise ValueError("Invalid triangle indices.")
        object.__setattr__(self, "vertices", points)
        object.__setattr__(self, "triangles", triangles)

    @property
    def dimensions(self):
        return len(self.vertices[0])

    def with_vertex(self, index, coordinates):
        if type(index) is not int or not 0 <= index < len(self.vertices):
            raise IndexError("Unknown vertex.")
        point = _vector(coordinates, self.dimensions)
        if self.vertices[index] == point:
            return self
        return replace(self, vertices=self.vertices[:index] + (point,) + self.vertices[index+1:])


@dataclass(frozen=True, slots=True)
class Style:
    color: str = "#2056a0"
    width: float = 1.5
    fill: str | None = None
    font_size: float = 13

    def __post_init__(self):
        for color in (self.color,) if self.fill is None else (self.color, self.fill):
            if type(color) is not str or not fullmatch(r"#[0-9a-fA-F]{6}", color):
                raise ValueError("Expected an RGB color in #rrggbb notation.")
        if not all(_number(v) and v > 0 and isfinite(v) for v in (self.width, self.font_size)):
            raise ValueError("Invalid line or font size.")


@dataclass(frozen=True, slots=True)
class Graphic:
    key: str
    geometry: Geometry
    layer: str = "default"
    transform: Transform | None = None
    style: Style = Style()
    label: str = ""

    def __post_init__(self):
        _check_identifier(self.key, "Graphic")
        _check_identifier(self.layer, "Layer")
        if type(self.geometry) is not Geometry or type(self.style) is not Style:
            raise TypeError("Expected a geometry and style.")
        if type(self.label) is not str or any(
                ord(c) < 32 or 0xd800 <= ord(c) <= 0xdfff or ord(c) in (65534, 65535) for c in self.label):
            raise ValueError("Invalid label.")
        if self.transform is None:
            object.__setattr__(self, "transform", Transform.identity(self.geometry.dimensions))
        if type(self.transform) is not Transform or len(self.transform.rows) != self.geometry.dimensions:
            raise ValueError("Incompatible transform.")
