"""Checked concatenation of revision-bound rectilinear grids, with bounded data windows."""
from dataclasses import dataclass
from math import isfinite, prod
from struct import Struct

from ..lifecycle import _ScopedView
from ..transport.cache import CachePolicy
from ..transport.memory import _hold_payload
from .arrays import _checkpoint
from .semantics import ArrayIssue, ArrayMismatch
from .virtual import ArrayWindow, VirtualArray, _place


@dataclass(frozen=True, slots=True, kw_only=True)
class GridContinuity:
    """Positive distances along the concatenation axis, in its declared unit."""
    max_gap: float | None = None
    expected_step: float | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.0

    def __post_init__(self):
        for v in (self.max_gap, self.expected_step, self.abs_tol, self.rel_tol):
            if v is not None and (type(v) not in (int, float) or not 0 <= v < float("inf")):
                raise ValueError("Expected finite nonnegative limits.")
        if (self.abs_tol is None or self.rel_tol is None or self.rel_tol >= 1
                or self.max_gap == 0 or self.expected_step == 0):
            raise ValueError("Expected positive spacing and relative tolerance below one.")

    def _close(self, a, b):
        # Do not coerce large integer timestamps to binary64 on the exact path.
        if a == b:
            return True
        if not (self.abs_tol or self.rel_tol):
            return False
        return abs(a - b) <= max(self.abs_tol, self.rel_tol * max(abs(a), abs(b)))


@dataclass(frozen=True, slots=True)
class GridSeam:
    index: int
    left: int | float
    right: int | float
    gap: int | float


class GridError(ArrayMismatch):
    """The source and axis use original order. Position is a vector offset or local cell."""
    def __init__(self, index, axis, field, position=None, *, expected=None, actual=None):
        self.position = position
        issue = ArrayIssue(index, axis, field, expected, actual)
        super().__init__(index, axis, field, issues=(issue,))


@dataclass(frozen=True, slots=True)
class GridPoint:
    coordinates: tuple[int | float, ...]
    value: bytes | None
    uncertainty: float | None


_DOUBLE = Struct("<d")
_TYPES = {"f16": "e", "float16": "e", "f32": "f", "float32": "f", "f64": "d", "float64": "d",
          "i8": "b", "int8": "b", "i16": "h", "int16": "h",
          "u8": "B", "uint8": "B", "u16": "H", "uint16": "H",
          "i32": "i", "int32": "i", "i64": "q", "int64": "q",
          "u32": "I", "uint32": "I", "u64": "Q", "uint64": "Q"}


@dataclass(frozen=True, slots=True)
class GridWindow:
    """C-order cells, packed 64-bit coordinate vectors, missing bytes and optional errors."""
    values: ArrayWindow
    coordinates: tuple[bytes, ...]
    formats: tuple[str, ...]
    missing: bytes
    uncertainties: bytes | None
    unknown: bytes

    @property
    def shape(self):
        return self.values.shape

    def cell(self, index):
        """Decode coordinates and uncertainty, leaving measured values in their source dtype."""
        if type(index) is not tuple or len(index) != len(self.shape):
            raise ValueError("Expected one index per output axis.")
        offset = 0
        coords = []
        for n, i, data, fmt in zip(self.shape, index, self.coordinates, self.formats):
            if type(i) is not int or not 0 <= i < n:
                raise IndexError("Cell outside grid window.")
            coords.append(Struct(fmt).unpack_from(data, 8*i)[0])
            offset = offset*n + i
        width = len(self.values.payload) // len(self.missing)
        value = None if self.missing[offset] else self.values.payload[offset*width:(offset+1)*width]
        error = None if self.unknown[offset] else _DOUBLE.unpack_from(self.uncertainties, offset*8)[0]
        return GridPoint(tuple(coords), value, error)


def _numeric(d, index, axis):
    code = _TYPES.get(d.dtype)
    if not code or d.byte_order == "opaque" or (axis is None and code not in "efd"):
        raise GridError(index, axis, "uncertainty_dtype" if axis is None else "coordinate_dtype")
    fmt = Struct(("<" if d.byte_order == "little" else ">") + code)
    if fmt.size != d.item_size:
        raise GridError(index, axis, "item_size")
    return fmt


def _check_spec(source, lookup, index):
    grid, labels = source.grid, source.semantics
    if grid is None:
        raise GridError(index, None, "grid")

    def get(ref, shape, field, axis=None):
        try:
            item = lookup(ref)
        except KeyError:
            raise GridError(index, axis, field + "_revision") from None
        if item.grid is not None:
            raise GridError(index, axis, "nested_grid")
        if item.descriptor.shape != shape:
            raise GridError(index, axis, field + "_shape", expected=shape, actual=item.descriptor.shape)
        return item

    shape = source.descriptor.shape
    for axis, ref in enumerate(grid.coordinates):
        vector = get(ref, (shape[axis],), "coordinate", axis)
        _numeric(vector.descriptor, index, axis)
        a, s = labels.axes[axis], vector.semantics
        if s and (s.quantity, s.unit, s.scale) != (a.quantity, a.unit, a.scale):
            raise GridError(index, axis, "coordinate_labels")
    for field in ("missing", "unknown"):
        ref = getattr(grid, field)
        if ref is not None:
            d = get(ref, shape, field).descriptor
            if d.dtype not in ("u8", "uint8") or d.item_size != 1:
                raise GridError(index, None, field + "_dtype")
    if grid.uncertainty is not None:
        errors = get(grid.uncertainty, shape, "uncertainty")
        _numeric(errors.descriptor, index, None)
        s = errors.semantics
        if s and (s.unit, s.axes, s.coordinate_system) != (labels.unit, labels.axes, labels.coordinate_system):
            raise GridError(index, None, "uncertainty_labels")


def _check_grids(sources):
    """Only rows in this committed inventory can satisfy a reference."""
    if not any(s.grid is not None for s in sources):
        return
    rows = {s.ref: s for s in sources}
    for i, source in enumerate(rows.values()):
        if source.grid is not None:
            _check_spec(source, rows.__getitem__, i)


def _check_grid_revisions(catalog, revisions, stored, *, blobs=None):
    """Resolve links against the proposed change plus committed history, never staged rows alone."""
    from ..revisions import ExternalSnapshot
    for i, ref in enumerate(revisions):
        source = catalog._sources.get(ref)
        if source is None or source.grid is None:
            continue
        _check_spec(source, catalog.source, i)
        for key in (ref, *source.grid.references):
            rev = revisions.get(key) or stored.get(key)
            side = catalog.source(key)
            if (rev is None or not isinstance(rev.snapshot, ExternalSnapshot)
                    or rev.snapshot.content != side.descriptor.content):
                raise GridError(i, None, "grid_revision")
            if blobs is not None and key != ref:
                blobs.add(rev.snapshot.content)


def _format(fmt):
    code = fmt.format[-1]
    return "<d" if code in "efd" else "<q" if code in "bhiq" else "<Q"


def _local_cell(part, axes, axis, shape, offset):
    result = [0] * len(shape)
    for dim, n in reversed(tuple(zip(axes, shape))):
        offset, i = divmod(offset, n)
        span = part.region[dim]
        result[dim] = span.start + (i - (part.offset if dim == axis else 0)) * span.step
    return tuple(result)


class GridArray(_ScopedView):
    """A session view. Coordinate checks precede publication, cell checks precede delivery."""

    def __init__(self, app, refs, *, axis, axes, authorize, continuity, max_output_bytes):
        if not callable(authorize) or type(continuity) is not GridContinuity:
            raise TypeError("Expected a grid policy and an access check.")
        if len(refs) > 1 and continuity.max_gap is None and continuity.expected_step is None:
            raise ValueError("Joining grids requires a maximum gap or an expected step.")
        self._authorize = authorize
        for ref in refs:
            self._require(ref)
        sources = tuple(app.array_source(r) for r in refs)
        self._view = VirtualArray(app, sources, axis=axis, axes=axes, authorize=authorize,
                                  max_output_bytes=max_output_bytes, _with_grid=True)
        self._sides = {}
        self._axis, self._axes = axis, self._view._axes
        self._budget = self._view._budget
        self._policy = continuity
        for i, source in enumerate(sources):
            if source.grid is None:
                raise GridError(i, None, "grid")
            for ref in source.grid.references:
                self._require(ref)
                if ref in self._sides:
                    continue
                side = app.array_source(ref)
                array = side.resolver.array(side.descriptor, max_output_bytes=max(max_output_bytes, 65536))
                if array._store._budget is not self._budget:
                    raise ValueError("All grid components must share one memory budget.")
                side.resolver._binding(side.descriptor.content, array)
                self._sides[ref] = side, array
            _check_spec(source, lambda ref: self._sides[ref][0], i)
        self._specs = tuple(s.grid for s in sources)
        self._formats = tuple(_format(self._codec(0, dim)) for dim in self._axes)
        self._seams = self._scan()
        self._check()

    def _require(self, ref):
        _checkpoint()
        if self._authorize(ref) is not True:
            raise PermissionError("Grid component access denied.")

    def _check(self):
        self._view._check()
        for ref, (source, array) in self._sides.items():
            self._require(ref)
            source.resolver._binding(source.descriptor.content, array)
        self._view._check()

    def _read_side(self, ref, region):
        source, array = self._sides[ref]
        self._require(ref)
        source.resolver._binding(source.descriptor.content, array)
        result = array.read(region, policy=CachePolicy.BYPASS)
        self._require(ref)
        return result.payload

    def _codec(self, index, axis):
        ref = self._specs[index].coordinates[axis]
        return _numeric(self._sides[ref][0].descriptor, index, axis)

    def _scan(self):
        seams = []
        policy = self._policy
        chunk = 8192 if self._budget is None else max(1, min(8192, self._budget.limit // 32))
        for dim, axis in enumerate(self._view._sources[0].semantics.axes):
            base = self._specs[0].coordinates[dim]
            first_fmt = self._codec(0, dim)
            previous = None
            for i, spec in enumerate(self._specs):
                ref = spec.coordinates[dim]
                if dim != self._axis:
                    if i and ref == base:
                        continue
                    previous = None
                fmt = self._codec(i, dim)
                if _format(fmt) != _format(first_fmt):
                    raise GridError(i, dim, "coordinate_kind")
                extent, = self._sides[ref][0].descriptor.shape
                for start in range(0, extent, chunk):
                    region = (slice(start, min(start + chunk, extent)),)
                    data = self._read_side(ref, region)
                    with _hold_payload(self._budget, len(data)):
                        other = self._read_side(base, region) if i and dim != self._axis else b""
                        with _hold_payload(self._budget, len(other)):
                            for j, (value,) in enumerate(fmt.iter_unpack(data)):
                                pos = start + j
                                if not isfinite(value):
                                    raise GridError(i, dim, "coordinate_finite", pos)
                                if other:
                                    expected = first_fmt.unpack_from(other, j * first_fmt.size)[0]
                                    if not policy._close(value, expected):
                                        raise GridError(i, dim, "coordinate", pos, expected=expected, actual=value)
                                if previous is not None:
                                    gap = (value - previous) * axis.direction
                                    if not isfinite(gap) or gap <= 0:
                                        raise GridError(i, dim, "seam_order" if not pos else "coordinate_order", pos)
                                    if dim == self._axis:
                                        if policy.max_gap is not None and gap > policy.max_gap and not policy._close(
                                                gap, policy.max_gap):
                                            raise GridError(i, dim, "gap", pos, expected=policy.max_gap, actual=gap)
                                        if policy.expected_step is not None and not policy._close(gap, policy.expected_step):
                                            raise GridError(i, dim, "step", pos, expected=policy.expected_step, actual=gap)
                                        if not pos:
                                            seams.append(GridSeam(i, previous, value, gap))
                                previous = value
                            del other
                    del data
        return tuple(seams)

    @property
    def seams(self):
        self._check()
        return self._seams

    @property
    def shape(self):
        return self._view.shape

    @property
    def semantics(self):
        return self._view.semantics

    @property
    def revisions(self):
        return self._view.revisions

    @property
    def dtype(self):
        return self._view.dtype

    @property
    def byte_order(self):
        return self._view.byte_order

    def close(self):
        self._view.close()
        self._release_owner()

    def source_cell(self, index, *, region=None):
        self._check()
        return self._view.source_cell(index, region=region)

    def sample_region(self, region, *, max_shape):
        self._check()
        return self._view.sample_region(region, max_shape=max_shape)

    def _vectors(self, selection):
        for dim, span, fmt in zip(self._axes, selection, self._formats):
            target = bytearray(len(span) * 8)
            encode = Struct(fmt)
            base = 0
            for i, spec in enumerate(self._specs):
                ref = spec.coordinates[dim]
                end = base + self._sides[ref][0].descriptor.shape[0]
                offset = max(0, (base - span.start + span.step - 1) // span.step)
                start = span.start + offset * span.step
                stop = min(span.stop, end)
                if start < stop:
                    data = self._read_side(ref, (slice(start-base, stop-base, span.step),))
                    with _hold_payload(self._budget, len(data)):
                        codec = self._codec(i, dim)
                        if codec.format == fmt:
                            target[offset*8:offset*8+len(data)] = data
                        else:
                            for j, (v,) in enumerate(codec.iter_unpack(data), offset):
                                if j % 8192 == 0:
                                    _checkpoint()
                                encode.pack_into(target, j*8, v)
                    del data
                if dim != self._axis or stop == span.stop:
                    break
                base = end
            yield bytes(target)
            del target

    def _scatter(self, part, shape, ref, target, *, numeric=False):
        desc = self._sides[ref][0].descriptor
        data = self._read_side(ref, part.region)
        with _hold_payload(self._budget, len(data)):
            if numeric:
                fmt = _numeric(desc, part.index, None)
                if fmt.format != "<d":
                    converted = bytearray(prod(part.plan.shape) * 8)
                    for j, (v,) in enumerate(fmt.iter_unpack(data)):
                        if j % 8192 == 0:
                            _checkpoint()
                        _DOUBLE.pack_into(converted, j*8, v)
                    data = converted
            with memoryview(target) as output:
                _place(output, data, desc.order, part, self._axes, self._axis, shape, 8 if numeric else 1)

    def _field_size(self, plan):
        # A window with no error estimates needs only the two masks.
        has_errors = any(self._specs[p.index].uncertainty is not None for p in plan.parts)
        return (10 if has_errors else 2) * prod(plan.shape)

    def _fields(self, plan):
        count = prod(plan.shape)
        has_errors = any(self._specs[p.index].uncertainty is not None for p in plan.parts)
        if not has_errors and all(self._specs[p.index].missing is None for p in plan.parts):
            return bytes(count), None, b"\x01" * count
        missing, unknown = bytearray(count), bytearray(count)
        errors = bytearray(count*8) if has_errors else None
        out_axis = self._axes.index(self._axis)
        stride = prod(plan.shape[out_axis+1:])
        block = plan.shape[out_axis] * stride
        for part in plan.parts:
            spec = self._specs[part.index]
            if spec.missing is not None:
                self._scatter(part, plan.shape, spec.missing, missing)
            if spec.unknown is not None:
                self._scatter(part, plan.shape, spec.unknown, unknown)
            if spec.uncertainty is not None:
                self._scatter(part, plan.shape, spec.uncertainty, errors, numeric=True)
            width = part.plan.shape[self._axis] * stride
            for start in range(part.offset * stride, count, block):
                for i in range(start, start + width):
                    if i % 8192 == 0:
                        _checkpoint()
                    if missing[i] > 1 or unknown[i] > 1:
                        raise GridError(part.index, None, "missing" if missing[i] > 1 else "unknown",
                                        _local_cell(part, self._axes, self._axis, plan.shape, i))
                    if spec.uncertainty is None or missing[i] or unknown[i]:
                        unknown[i] = 1
                        if spec.uncertainty is not None:
                            _DOUBLE.pack_into(errors, i*8, 0)
                    else:
                        value = _DOUBLE.unpack_from(errors, i*8)[0]
                        if value < 0 or not isfinite(value):
                            raise GridError(part.index, None, "uncertainty",
                                            _local_cell(part, self._axes, self._axis, plan.shape, i))
        return bytes(missing), bytes(errors) if errors is not None else None, bytes(unknown)

    def read(self, region):
        """Return one immutable, fully checked window or raise without exposing partial data."""
        self._check()
        selection = self._view._selection(region)
        plan = self._view._plan(selection)
        fields = self._field_size(plan)
        vectors = 8 * sum(plan.shape)
        if plan.output_bytes + fields + vectors > self._view._limit:
            raise MemoryError("Grid window including coordinates and masks exceeds the output limit.")
        with _hold_payload(self._budget, fields + vectors):
            with _hold_payload(self._budget, fields):
                missing, errors, unknown = self._fields(plan)
            with _hold_payload(self._budget, 8 * max(plan.shape)):
                coordinates = tuple(self._vectors(selection))
            values = self._view._read_planned(plan, {})
            self._check()
            return GridWindow(values, coordinates, self._formats, missing, errors, unknown)

    def validate(self, *, tile_cells=8192):
        """Audit all side arrays in bounded tiles without reading the measured values."""
        if type(tile_cells) is not int or tile_cells < 1:
            raise ValueError("Expected a positive tile size.")
        self._check()
        self._scan()
        if all(g.missing is None and g.uncertainty is None for g in self._specs):
            self._check()
            return
        extent = []
        width = 10 if any(g.uncertainty is not None for g in self._specs) else 2
        remaining = min(tile_cells, self._view._limit // max(width, self._view._width))
        if self._budget is not None:
            remaining = min(remaining, self._budget.limit // (4*width))
        if not remaining:
            raise MemoryError("Insufficient grid audit budget for one cell.")
        for n in reversed(self.shape):
            extent.append(min(n, remaining))
            remaining //= extent[-1]
        extent.reverse()
        starts = [0] * len(extent)
        while True:
            region = tuple(slice(s, min(s+d, n)) for s, d, n in zip(starts, extent, self.shape))
            plan = self._view.plan(region)
            with _hold_payload(self._budget, 2 * self._field_size(plan)):
                self._fields(plan)
            for i in reversed(range(len(extent))):
                starts[i] += extent[i]
                if starts[i] < self.shape[i]:
                    break
                starts[i] = 0
            else:
                break
        self._check()
