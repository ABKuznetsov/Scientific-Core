"""Time-aligned display windows over host-selected local observations."""
from bisect import bisect_left, bisect_right
from array import array
import sys
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from math import ceil, isfinite, ulp
from operator import index as integer_index
from types import MappingProxyType

from ..identity import RevisionRef
from ..lifecycle import ScopeClosed, _ScopedView
from ..runtime.context import _active
from ..runtime.diagnostics import _counters


def _check():
    context = _active.get()
    if context is not None:
        context.checkpoint()


def _number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


@dataclass(frozen=True, slots=True)
class UniformAxis:
    """Increasing x[i] = start + (offset + i) * step without a coordinate array."""
    count: int
    start: int | float = 0
    step: int | float = 1
    offset: int = field(default=0, kw_only=True)

    def __post_init__(self):
        if (type(self.count) is not int or not 1 <= self.count <= sys.maxsize
                or type(self.offset) is not int or not 0 <= self.offset <= sys.maxsize-self.count
                or not _number(self.start) or not _number(self.step) or self.step <= 0):
            raise ValueError("Expected a finite uniform axis with a positive length and step.")
        if type(self.start) is int and type(self.step) is int:
            return
        # Bound both rounding errors over the entire interval, including cancellation
        # near zero. Reject ambiguous spacing instead of silently merging timestamps.
        try:
            origin, step = float(self.start), float(self.step)
            delta = step * (self.offset + self.count - 1)
            end = origin + delta
        except OverflowError as error:
            raise ValueError("Floating axis exceeds the representable range.") from error
        if (origin != self.start or step != self.step or not isfinite(end)
                or self.offset + self.count > 2**53 or self.count > 1 and
                step <= ulp(delta) + max(ulp(origin), ulp(end))):
            raise ValueError("Use integer ticks for this axis precision.")
        object.__setattr__(self, "start", origin)
        object.__setattr__(self, "step", step)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self.start + (self.offset+i)*self.step for i in range(*index.indices(self.count)))
        i = integer_index(index)
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(index)
        return self.start + (self.offset+i)*self.step


def _fraction(x, a, b):
    span = b - a
    if _number(span) and _number(x - a):
        return (x - a) / span
    return (x / 2 - a / 2) / (b / 2 - a / 2)


def _lerp(a, b, t):
    if t == 0:
        return a
    if t == 1:
        return b
    return a + (b - a) * t if _number(b - a) else a * (1 - t) + b * t


@dataclass(frozen=True, slots=True)
class SeriesCurve:
    """Original sample positions and coordinates. None separates continuous runs."""

    indices: tuple[int | None, ...]
    points: tuple[tuple[int | float, int | float] | None, ...]
    bounds: tuple[int | float, int | float] | None


@dataclass(frozen=True, slots=True)
class SeriesWindow:
    """Source interval [first, stop), physical column count and visible channel curves."""

    revision: RevisionRef | None
    first: int
    stop: int
    pixels: int | None
    curves: Mapping[str, SeriesCurve]
    # One shared axis for all continuous M4 curves, never a link to another frame.
    _edges: tuple = field(default=(), compare=False, repr=False)


def _extrema(values, left, right):
    chunk = values[left:right]
    if type(chunk) is memoryview:
        chunk = tuple(chunk)
    return left + chunk.index(min(chunk)), left + chunk.index(max(chunk))


class _ColumnCache:
    """Idle native blocks decoded by a managed column participate in host eviction."""

    def __init__(self, group, limit, width):
        self._group = group
        self._lock = group._host._lock
        self.cache_bytes = limit * width
        self._limit = limit
        self._cache = OrderedDict()
        self._cached_size = 0
        with group._scope._guard(), self._lock:
            group._register_cache(self)

    def _evict_oldest(self):
        size = self._cache.popitem(last=False)[1].nbytes
        self._cached_size -= size
        return size

    def get(self, start):
        with self._lock:
            if self._group._stopped:
                raise ScopeClosed("Column group closed.")
            if start in self._cache:
                self._cache.move_to_end(start)
                return self._cache[start]

    def put(self, start, block):
        with self._lock:
            if self._group._stopped:
                raise ScopeClosed("Column group closed.")
            if self._group.pressure == "memory" or start in self._cache:
                return
            capacity = self._group._cache_capacity(self)
            if block.nbytes <= capacity:
                while len(self._cache) >= self._limit or self._cached_size + block.nbytes > capacity:
                    self._evict_oldest()
                self._cache[start] = block
                self._cached_size += block.nbytes

    def close(self):
        with self._lock:
            self._cache.clear()
            self._cached_size = 0


class NumericColumn:
    """Fixed-width local values or a bounded cache over immutable host-supplied blocks."""

    def __init__(self, length, read, *, format="d", block_size=8192, cache_blocks=2):
        if (type(length) is not int or length < 1 or not callable(read)
                or type(block_size) is not int or block_size < 1
                or type(cache_blocks) is not int or cache_blocks < 1
                or format not in ("d", "f", "q", "i")):
            raise ValueError("Invalid numeric column provider.")
        self._length, self._read, self._format = length, read, format
        self._size, self._limit = block_size, cache_blocks
        self._cache = OrderedDict()
        self._width = array(format).itemsize
        self._guard = None
        self._identity = None
        self._managed = None
        self._mapped = None
        self._batch_source = None
        self._lease = None
        self._dense = False
        self._shift = 0

    @property
    def access_mode(self):
        """Current representation of a shared column, or the ordinary local provider."""
        if self._mapped is not None:
            return "mapped"
        return "blocks" if self._lease is not None else "local"

    @classmethod
    def compact(cls, values, *, format="d"):
        """Own one immutable native numeric buffer. Integers can use format='q'."""
        if format not in ("d", "f", "q", "i"):
            raise ValueError("Unsupported numeric type.")
        data = array(format, values)
        frozen = data.tobytes()
        column = cls(len(data), lambda start, stop: frozen, format=format, block_size=len(data), cache_blocks=1)
        def identity(digest):
            digest.update(b"compact")
            with memoryview(frozen) as raw:
                for i in range(0, len(raw), 1024**2):
                    _check()
                    digest.update(raw[i:i + 1024**2])
        column._identity = identity
        # Only compact columns own frozen native bytes. A callback-backed
        # integer column still has to validate the provider's blocks.
        column._dense = True if format in ("i", "q") else None
        return column

    def _all_finite(self):
        if self._dense is None:
            block = self._block(0)
            for i in range(0, len(block), 4096):
                _check()
                if not all(map(isfinite, block[i:i+4096])):
                    self._dense = False
                    return False
            self._dense = True
        return self._dense

    @classmethod
    @contextmanager
    def mapped(cls, resolver, descriptor, *, format="d"):
        """Pin a verified native raw column for one trusted local plotting session."""
        from .arrays import ArrayDescriptor
        from ..transport.chunks import SealedDiskResolver
        if type(resolver) is not SealedDiskResolver or type(descriptor) is not ArrayDescriptor:
            raise TypeError("Expected a sealed disk resolver and an array descriptor.")
        if (len(descriptor.shape) != 1 or format not in ("d", "f", "q", "i")
                or descriptor.item_size != array(format).itemsize
                or descriptor.byte_order != sys.byteorder):
            raise ValueError("Expected a one-dimensional native numeric array.")
        source = resolver.array(descriptor)
        column = cls.from_array(source, format=format, block_size=descriptor.shape[0], cache_blocks=1)

        expired = False

        def guard():
            resolver._store._require_open()
            if expired:
                raise ScopeClosed("Mapped numeric column has expired.")

        column._guard = guard
        with resolver._raw_column(descriptor.content) as data, data.cast(format) as native:
            column._mapped = native
            try:
                yield column
            finally:
                expired = True
                column._mapped = None

    @classmethod
    def from_array(cls, source, *, format="d", block_size=8192, cache_blocks=2):
        """Use a one-dimensional chunked or virtual array in the host's numeric format."""
        from .arrays import ChunkedArray
        from .virtual import VirtualArray
        from ..transport.chunks import _SealedStore
        if type(source) not in (ChunkedArray, VirtualArray) or format not in ("d", "f", "q", "i"):
            raise TypeError("Expected a dense numeric array.")
        virtual = type(source) is VirtualArray
        arrays = tuple(source._arrays) if virtual else (source,)
        desc = arrays[0].descriptor
        shape = source.shape if virtual else desc.shape
        if len(shape) != 1 or desc.item_size != array(format).itemsize or desc.byte_order == "opaque":
            raise ValueError("Expected one fixed-width numeric axis with known byte order.")

        def read(start, stop):
            payload = source.read((slice(start, stop),)).payload
            if desc.byte_order == sys.byteorder:
                return payload
            values = array(format)
            values.frombytes(payload)
            values.byteswap()
            return values.tobytes()
        column = cls(shape[0], read, format=format, block_size=block_size, cache_blocks=cache_blocks)
        if virtual:
            column._guard = source._check
        elif isinstance(source._store, _SealedStore):
            column._guard = source._store._require_open
            if desc.byte_order == sys.byteorder:
                column._batch_source = source
        group = source._group if virtual else getattr(source._store, "group", None)
        if group is not None:
            column._managed = _ColumnCache(group, cache_blocks, block_size * column._width)
        if all(isinstance(a._store, _SealedStore) for a in arrays):
            def identity(digest):
                digest.update(b"sealed" + desc.byte_order.encode())
                for a in arrays:
                    digest.update(bytes.fromhex(a._manifest._digest()))
            column._identity = identity
        return column

    @property
    def cached_bytes(self):
        if self._managed is not None:
            with self._managed._lock:
                return self._managed._cached_size
        return sum(block.nbytes for block in self._cache.values())

    def __len__(self):
        return self._length

    def _block(self, i):
        if self._guard is not None:
            self._guard()
        if self._mapped is not None:
            return self._mapped
        if self._lease is not None:
            return self._lease.block(i + self._shift)
        start = i - i % self._size
        if self._managed is not None:
            cached = self._managed.get(start)
            if cached is not None:
                return cached
        elif start in self._cache:
            self._cache.move_to_end(start)
            return self._cache[start]
        _check()
        stop = min(start + self._size, self._length)
        data = self._read(start, stop)
        if type(data) is not bytes or len(data) != self._width * (stop - start):
            raise ValueError("Provider returned an invalid numeric block.")
        block = memoryview(data).cast(self._format)
        if self._managed is not None:
            self._managed.put(start, block)
            return block
        if len(self._cache) >= self._limit:
            self._cache.popitem(last=False)
        self._cache[start] = block
        return block

    def __iter__(self):
        if self._lease is not None:
            yield from self._lease.iterate(self)
            return
        if self._mapped is not None:
            # A paused external iterator must never export a live mapping.
            for i in range(self._length):
                yield self[i]
            return
        for start in range(0, self._length, self._size):
            yield from self._block(start)

    def _scan(self):
        """Internal bulk traversal. Never expose a paused view of a leased block."""
        if self._lease is None:
            yield from self
            return
        i = 0
        while i < len(self):
            offset = (self._shift + i) % self._size
            count = min(self._size - offset, len(self) - i)
            with self._block(i)[offset:offset+count] as part:
                yield from part
            i += count

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            if self._shift and step == 1 and start < stop:
                # The first block can also be held by a reader of the entire column.
                def aligned():
                    i = start
                    while i < stop:
                        offset = (self._shift + i) % self._size
                        n = min(stop - i, self._size - offset)
                        yield from self._block(i)[offset:offset+n]
                        i += n
                return tuple(aligned())
            if step == 1 and start < stop and start // self._size == (stop - 1) // self._size:
                pos = start % self._size
                return tuple(self._block(start)[pos:pos+stop-start])
            if step == 1 and start < stop:
                def parts():
                    for base in range(start - start % self._size, stop, self._size):
                        yield from self._block(base)[max(0, start-base):stop-base]
                return tuple(parts())
            return tuple(self[i] for i in range(start, stop, step))
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        return self._block(index)[(index + self._shift) % self._size]


_BLOCK = 64


@contextmanager
def _allocate(reservation, size, replaced=0):
    """Reserve new tree buffers before allocation, including overlap on replacement."""
    if reservation is None or not size:
        yield
        return
    from ..resources import Resources
    before = reservation.request
    total = before.memory_bytes + size
    reservation.resize(Resources(memory_bytes=total))
    try:
        yield
    except BaseException:
        reservation.resize(before)
        raise
    if replaced:
        reservation.resize(Resources(memory_bytes=total - replaced))


class _NumericTree:
    """Keep extrema in native arrays so parent nodes never fetch source blocks."""

    def __init__(self, size, format):
        self._indices = array("q", [0]) * (size * 2)
        self._values = array(format, [0]) * (size * 2)

    def __len__(self):
        return len(self._indices) // 2

    def __setitem__(self, index, pair):
        for i, (value, pos) in enumerate(pair, 2 * index):
            self._values[i], self._indices[i] = value, pos

    def __getitem__(self, index):
        i = 2 * index
        return (self._values[i], self._indices[i]), (self._values[i + 1], self._indices[i + 1])


class _Run:
    """A contiguous valid interval. Build an extrema tree only for wide buckets."""

    __slots__ = ("start", "stop", "tree", "reservation", "endpoints", "lease")

    def __init__(self, start, stop):
        self.start = start
        self.stop = stop
        self.tree = None
        self.endpoints = None
        self.reservation = None
        self.lease = None

    def release_index(self):
        if self.lease is not None:
            owner, self.lease = self.lease, None
            self.tree = self.endpoints = None
            owner.release_index(self)

    def tree_bytes(self, values):
        return 4 * ((self.stop - self.start) // _BLOCK) * (array("q").itemsize + values._width)

    def _index(self, values, endpoints=False):
        if (self.tree is None or self.lease is not None) and type(values) is NumericColumn and values._lease is not None:
            values._lease.index(self, values, endpoints)
            return
        charge = self.tree_bytes(values) if self.tree is None and type(values) is NumericColumn else 0
        size = (self.stop - self.start) // _BLOCK
        if endpoints:
            charge += 2 * size * values._width
        with _allocate(self.reservation, charge):
            ends = array(values._format, [0]) * (2 * size) if endpoints else None
            if self.tree is None:
                self._build(values, ends)
            else:
                # The tree can also have been restored from the existing v1 format.
                for i in range(size):
                    if not i % 64:
                        _check()
                    start = self.start + i * _BLOCK
                    ends[2*i], ends[2*i+1] = values[start], values[start + _BLOCK - 1]
            self.endpoints = ends

    def _build(self, values, ends):
        size = (self.stop - self.start) // _BLOCK
        tree = _NumericTree(2 * size, values._format) if type(values) is NumericColumn else [None] * (2 * size)
        if type(values) is NumericColumn and values._size >= len(values) and not values._shift:
            values = values._block(0)
        for i in range(size):
            if i % 64 == 0:
                _check()
            start = self.start + _BLOCK * i
            samples = values[start:start + _BLOCK]
            if type(samples) is memoryview:
                samples = tuple(samples)
            if ends is not None:
                ends[2*i], ends[2*i+1] = samples[0], samples[-1]
            low, high = min(samples), max(samples)
            tree[size + i] = ((low, start + samples.index(low)), (high, -(start + samples.index(high))))
        for i in range(size - 1, 0, -1):
            if i % 1024 == 0:
                _check()
            a, b = tree[2 * i]
            c, d = tree[2 * i + 1]
            tree[i] = min(a, c), max(b, d)
        self.tree = tree

    def extrema(self, values, start, stop):
        if stop - start <= 2 * _BLOCK:
            return _extrema(values, start, stop)
        if self.tree is None:
            self._index(values)
        size = len(self.tree) // 2
        left = (start - self.start + _BLOCK - 1) // _BLOCK
        right = (stop - self.start) // _BLOCK
        a, b = self.start + left * _BLOCK, self.start + right * _BLOCK
        pairs = []
        for lo, hi in ((start, a), (b, stop)):
            if lo < hi:
                i, j = _extrema(values, lo, hi)
                pairs.append(((values[i], i), (values[j], -j)))
        left += size
        right += size
        while left < right:
            if left % 2:
                pairs.append(self.tree[left])
                left += 1
            if right % 2:
                right -= 1
                pairs.append(self.tree[right])
            left //= 2
            right //= 2
        return min(p[0] for p in pairs)[1], -max(p[1] for p in pairs)[1]


def _runs(values, breaks, positive):
    start = None
    runs = []
    if (type(values) is NumericColumn and not positive and
            (values._all_finite() or (values._lease is not None and values._format in ("i", "q")))):
        _check()
        if values._guard is not None:
            values._guard()
        start = 0
        for stop in sorted(breaks):
            runs.append(_Run(start, stop))
            start = stop
        runs.append(_Run(start, len(values)))
        return tuple(runs)
    if type(values) is NumericColumn and values._mapped is not None:
        values = values._block(0)
    scan = values._scan() if type(values) is NumericColumn and values._lease is not None else values
    for i, v in enumerate(scan):
        if i % 4096 == 0:
            _check()
        if v is not None and type(v) not in (int, float):
            raise ValueError("Samples must be numbers or None.")
        valid = _number(v) and (not positive or v > 0)
        if start is not None and (not valid or i in breaks):
            runs.append(_Run(start, i))
            start = None
        if start is None and valid:
            start = i
    if start is not None:
        runs.append(_Run(start, len(values)))
    return tuple(runs)


def _edges(times, start, end, first, stop, pixels, m4, integer_axis):
    # An inclusive interval with two steps per column has 2W+1 observations.
    if not pixels or stop - first <= (1 if m4 else 2 * pixels + 1):
        return ()
    span = end - start
    if m4 and stop - first <= 2 * pixels:
        # A sparse series can still have dense clusters. Walk samples instead
        # of every empty column when the viewport is very wide.
        boundaries = []
        previous = None
        for i in range(first, stop):
            if not i % 1024:
                _check()
            x = times[i]
            if type(x) is int and type(span) is int:
                col = (x - start) * pixels // span
            else:
                col = int(_fraction(x, start, end) * pixels)
            col = min(pixels - 1, col)
            if previous is not None and col != previous:
                boundaries.append(i)
            previous = col
        boundaries.append(stop)
        return tuple(boundaries)
    # Keep integer clocks exact even when absolute timestamps exceed 2**53.
    integer = type(span) is int and (not m4 or integer_axis)
    regular = integer and integer_axis and type(times) in (range, UniformAxis)
    if regular:
        origin = times[0]
    result = []
    pos = first
    for i in range(1, pixels):
        if i % 256 == 0:
            _check()
        edge = start + (span * i + pixels - 1) // pixels if integer else _lerp(start, end, i / pixels)
        next_pos = (min(stop, (edge-origin+times.step-1)//times.step)
                    if regular else bisect_left(times, edge, pos, stop))
        if next_pos > pos:
            result.append(next_pos)
            pos = next_pos
            if pos == stop:
                # The last sample may fall well before the view's right edge.
                return tuple(result)
    result.append(stop)
    return tuple(result)


def _overlap(first, edges, previous):
    """Partition a new M4 grid into consecutive equal and changed sample intervals."""
    if (previous is None or not previous._edges or first >= previous.stop
            or edges[-1] <= previous.first):
        return ()
    old = previous._edges
    j = bisect_right(old, first)
    left = first
    spans = []
    start = 0
    reused = False
    for k, right in enumerate(edges):
        if not k % 256:
            _check()
        while j < len(old) and old[j] <= left:
            j += 1
        match = (j < len(old) and right == old[j]
                 and left == (old[j-1] if j else previous.first))
        if match != reused:
            if k > start:
                spans.append((start, k, reused))
            start, reused = k, match
        left = right
    if not spans and not reused:
        return ()
    spans.append((start, len(edges), reused))
    return spans


def _column_plan(first, edges, length):
    """Whole-tree nodes per bucket, in chronological order, for aligned dense runs."""
    plan = []
    size = length // _BLOCK
    for i, stop in enumerate(edges):
        if not i % 256:
            _check()
        if stop - first <= 2 * _BLOCK:
            plan.append(None)
        else:
            left = (first + _BLOCK - 1) // _BLOCK
            right = stop // _BLOCK
            a, b = left * _BLOCK, right * _BLOCK
            left += size
            right += size
            head, tail = [], []
            while left < right:
                if left % 2:
                    head.append(left * 2)
                    left += 1
                if right % 2:
                    right -= 1
                    tail.append(right * 2)
                left //= 2
                right //= 2
            # The leaves cover complete blocks only. The final short block
            # has no node and must always be read if the bucket includes it.
            prefix = 2 * (size + first // _BLOCK) if first < a else None
            suffix = 2 * (size + b // _BLOCK) if b < stop and b < size * _BLOCK else None
            nodes = head + tail[::-1]
            plan.append((a, b, nodes[0], tuple(nodes[1:]), prefix, suffix))
        first = stop
    return plan


def _planned_extrema(values, tree, start, stop, plan):
    """Use whole-leaf bounds to prune partial blocks, keeping the earliest tie."""
    a, b, root, nodes, prefix, suffix = plan
    data, indices = tree._values, tree._indices
    # A planned bucket is wider than two blocks and contains a full node.
    minimum, maximum = data[root], data[root+1]
    low, high = indices[root], -indices[root+1]
    for i in nodes:
        value = data[i]
        if value < minimum:
            minimum, low = value, indices[i]
        value = data[i+1]
        if value > maximum:
            maximum, high = value, -indices[i+1]
    # Equal extrema on the left are earlier, those on the right are later.
    if prefix is not None and (data[prefix] <= minimum or data[prefix+1] >= maximum):
        i, j = indices[prefix], -indices[prefix+1]
        if i < start or j < start:
            i, j = _extrema(values, start, a)
            lower, upper = values[i], values[j]
        else:
            lower, upper = data[prefix], data[prefix+1]
        if lower <= minimum:
            minimum, low = lower, i
        if upper >= maximum:
            maximum, high = upper, j
    if suffix is not None:
        if data[suffix] >= minimum and data[suffix+1] <= maximum:
            return low, high, minimum, maximum
        i, j = indices[suffix], -indices[suffix+1]
        if i >= stop or j >= stop:
            i, j = _extrema(values, b, stop)
            lower, upper = values[i], values[j]
        else:
            lower, upper = data[suffix], data[suffix+1]
    elif b < stop:
        i, j = _extrema(values, b, stop)
        lower, upper = values[i], values[j]
    else:
        return low, high, minimum, maximum
    if lower < minimum:
        minimum, low = lower, i
    if upper > maximum:
        maximum, high = upper, j
    return low, high, minimum, maximum


class _BoundaryValues:
    """Short-lived accessor over index endpoints, gathered leaves and the original column."""
    __slots__ = ("row", "ends", "leaves")

    def __init__(self, row, ends):
        self.row, self.ends, self.leaves = row, ends, {}

    def __len__(self):
        return len(self.row)

    def __getitem__(self, index):
        if isinstance(index, slice):
            leaf, offset = divmod(index.start, _BLOCK)
            if leaf in self.leaves and index.stop <= (leaf+1)*_BLOCK:
                return self.leaves[leaf][offset:index.stop - leaf*_BLOCK]
        else:
            leaf, offset = divmod(index, _BLOCK)
            if self.ends is not None and 2*leaf < len(self.ends) and offset in (0, _BLOCK-1):
                return self.ends[2*leaf + (offset != 0)]
            if leaf in self.leaves:
                return self.leaves[leaf][offset]
        return self.row[index]


def _edge_leaves(first, edges, neighbors, spans, length, indexed):
    """Only partial leaves and missing endpoints need original samples."""
    leaves = set()

    def need(i):
        leaf, offset = divmod(i, _BLOCK)
        if not indexed or offset not in (0, _BLOCK-1) or leaf >= length // _BLOCK:
            leaves.add(leaf)

    for left, _, part, _ in spans or ((first, edges[-1], edges, None),):
        if part is None:
            continue
        for right in part:
            if right - left <= 2 * _BLOCK:
                # Small adjacent queries already amortize a full block read.
                return ()
            need(left)
            need(right-1)
            left = right
    # A reused outer M4 bin also has its adjacent sample in the prior frame.
    if neighbors and first and (not spans or spans[0][2] is not None):
        need(first-1)
    if neighbors and edges[-1] < length and (not spans or spans[-1][2] is not None):
        need(edges[-1])
    return tuple(sorted(leaves))


@contextmanager
def _gather_edges(rows, first, edges, neighbors, spans, length):
    """One bounded sparse gather per store. The normal cache handles dense or small windows."""
    from .arrays import read_many
    from ..transport.memory import _hold_payload

    grids, groups = {}, {}
    total = 0
    for view in rows.values():
        row = view.row
        source = row._batch_source
        if source is None or row._size < _BLOCK:
            continue
        indexed = view.ends is not None
        if indexed not in grids:
            grids[indexed] = _edge_leaves(first, edges, neighbors, spans, length, indexed)
        leaves = grids[indexed]
        if len(leaves) <= row._limit or len({i*_BLOCK // row._size for i in leaves}) <= row._limit:
            continue
        size = len(leaves) * _BLOCK * row._width
        if size > source._limit or total + size > 512 * 1024:
            continue
        total += size
        groups.setdefault(source._store, []).append((view, leaves, size))

    with ExitStack() as stack:
        for store, channels in groups.items():
            _check()
            requests = [(view.row._batch_source, (slice(i*_BLOCK, min((i+1)*_BLOCK, length)),))
                        for view, leaves, _ in channels for i in leaves]
            size = sum(cost for _, _, cost in channels)
            try:
                parts = read_many(requests, max_output_bytes=size)
                # The batch has released its scratch space. Only retain the payload.
                stack.enter_context(_hold_payload(store._budget, size))
            except MemoryError:
                # Preserve the existing single-block path for a small worker grant.
                parts = None
                continue
            it = iter(parts)
            for view, leaves, _ in channels:
                view.leaves = {i: memoryview(next(it).payload).cast(view.row._format) for i in leaves}
            del parts, it
        try:
            yield
        finally:
            for view in rows.values():
                view.leaves.clear()


def _dense_curve(times, values, tree, first, edges, neighbors, remaining, m4, plan):
    """One continuous numeric run. Batch original positions before building points."""
    indices = [first-1] if neighbors and first else []
    append = indices.append
    low = high = values[first]
    # Materialize blocked points while the boundary blocks are still warm.
    # A distant indexed peak must not evict the next boundary block.
    blocked = [] if type(values) is not memoryview else None
    left = first
    for k, right in enumerate(edges):
        if not k % 256:
            _check()
        if m4 or k == 0:
            append(left)
        if (plan[k] is None and tree is not None and left % _BLOCK == 0
                and right % _BLOCK == 0):
            # A warm tree already has exact answers for one or two whole leaves.
            node = len(tree) + 2 * (left // _BLOCK)
            data, positions = tree._values, tree._indices
            minimum, maximum = data[node], data[node+1]
            i, j = positions[node], -positions[node+1]
            if right - left == 2 * _BLOCK:
                if data[node+2] < minimum:
                    minimum, i = data[node+2], positions[node+2]
                if data[node+3] > maximum:
                    maximum, j = data[node+3], -positions[node+3]
        elif plan[k] is None:
            i, j = _extrema(values, left, right)
            minimum, maximum = values[i], values[j]
        else:
            i, j, minimum, maximum = _planned_extrema(values, tree, left, right, plan[k])
        if minimum < low:
            low = minimum
        if maximum > high:
            high = maximum
        if i > j:
            earlier, later = j, i
        else:
            earlier, later = i, j
        if earlier != indices[-1]:
            append(earlier)
        if later != earlier:
            append(later)
        if m4 and indices[-1] != right-1:
            append(right-1)
        if len(indices) > remaining:
            raise MemoryError("Series window exceeds the point limit.")
        if blocked is not None:
            for pos in range(len(blocked), len(indices)):
                index = indices[pos]
                value = minimum if index == i else maximum if index == j else values[index]
                blocked.append((times[index], value))
        left = right
    if indices[-1] != left-1:
        append(left-1)
    if neighbors and left < len(values):
        append(left)
    if len(indices) > remaining:
        raise MemoryError("Series window exceeds the point limit.")
    if blocked is None:
        points = tuple([(times[i], values[i]) for i in indices])
    else:
        for index in indices[len(blocked):]:
            blocked.append((times[index], values[index]))
        points = tuple(blocked)
    return SeriesCurve(tuple(indices), points, (low, high))


def _incremental_curve(times, values, run, first, edges, neighbors, remaining, spans, old):
    """Reuse only entire equal M4 bins. Recompute bounds without either offscreen neighbour."""
    metrics = _counters()
    indices, points = [], []
    low = high = None

    def neighbor(index):
        pos = bisect_left(old.indices, index)
        if pos < len(old.indices) and old.indices[pos] == index:
            points.append(old.points[pos])
        else:
            points.append((times[index], values[index]))
        indices.append(index)

    if neighbors and first:
        neighbor(first-1)
    for left, right, part, plan in spans:
        _check()
        room = remaining - len(indices)
        if part is None:
            a = bisect_left(old.indices, left)
            b = bisect_left(old.indices, right, a)
            if b - a > room:
                raise MemoryError("Series window exceeds the point limit.")
            indices.extend(old.indices[a:b])
            points.extend(old.points[a:b])
            if metrics is not None:
                metrics.reused_plot_points += b-a
            for i in range(a, b):
                if not i % 1024:
                    _check()
                y = old.points[i][1]
                if low is None or y < low:
                    low = y
                if high is None or y > high:
                    high = y
        else:
            if type(values) is tuple:
                fresh = _curve(times, values, (run,), left, right, part, False, room, True)
            else:
                fresh = _dense_curve(times, values, run.tree, left, part, False, room, True, plan)
            indices.extend(fresh.indices)
            points.extend(fresh.points)
            if low is None or fresh.bounds[0] < low:
                low = fresh.bounds[0]
            if high is None or fresh.bounds[1] > high:
                high = fresh.bounds[1]
    if neighbors and edges[-1] < len(values):
        neighbor(edges[-1])
    if len(indices) > remaining:
        raise MemoryError("Series window exceeds the point limit.")
    return SeriesCurve(tuple(indices), tuple(points), (low, high))


def _positions(run, values, left, right, edges, m4):
    if not edges:
        yield from range(left, right)
        return
    yield left
    previous = left
    for i in range(bisect_right(edges, left), len(edges)):
        if i % 256 == 0:
            _check()
        stop = min(edges[i], right)
        if m4 and previous != left:
            yield left
            previous = left
        low, high = run.extrema(values, left, stop)
        if low > high:
            low, high = high, low
        if low != previous:
            yield low
        if high != low:
            yield high
        previous = high
        if m4 and previous != stop - 1:
            yield stop - 1
            previous = stop - 1
        if stop == right:
            break
        left = stop
    if previous != right - 1:
        yield right - 1


def _curve(times, values, runs, first, stop, edges, neighbors, remaining, m4):
    indices = []
    points = []
    low = high = None

    def emit(index):
        if len(points) >= remaining:
            raise MemoryError("Series window exceeds the point limit.")
        indices.append(index)
        if index is None:
            points.append(None)
            return
        value = values[index]
        points.append((times[index], value))
        return value

    for k in range(bisect_right(runs, first, key=lambda run: run.stop), len(runs)):
        run = runs[k]
        if run.start >= stop:
            break
        if k % 256 == 0:
            _check()
        left, right = max(first, run.start), min(stop, run.stop)
        if left == right and not neighbors:
            continue
        if points:
            emit(None)
        if neighbors and left > run.start:
            emit(left - 1)
        if left < right:
            if not edges and right - left > remaining - len(indices):
                raise MemoryError("Series window exceeds the point limit.")
            for i in _positions(run, values, left, right, edges, m4):
                if len(indices) % 4096 == 0:
                    _check()
                v = emit(i)
                if low is None or v < low:
                    low = v
                if high is None or v > high:
                    high = v
        if neighbors and right < run.stop:
            emit(right)
    return SeriesCurve(tuple(indices), tuple(points), None if low is None else (low, high))


class TimeSeries(_ScopedView):
    """One local owner, one immutable source. Reuse across zoom, pan and channel changes."""

    @classmethod
    def _from_stream(cls, snapshot, times, channels):
        # A pinned generation supplies its own dynamic runs and extrema trees.
        series = cls.__new__(cls)
        series._stream = snapshot
        series._times = times
        series._integer_axis = type(times.step) is int
        series._channels = channels
        series._guards = (snapshot._check,)
        series._breaks = frozenset()
        series._revision = series._layout = series._reservation = None
        series._runs = {}
        series._cache = OrderedDict()
        series._limit = series._cached = 0
        return series

    def __init__(self, times, channels, *, revision=None, breaks=(), cache_points=100_000,
                 resource_group=None):
        self._stream = None
        if revision is not None and type(revision) is not RevisionRef:
            raise TypeError("Expected an exact revision reference.")
        if type(cache_points) is not int or cache_points < 0:
            raise ValueError("Expected a nonnegative cache capacity.")
        if not isinstance(channels, Mapping) or not channels:
            raise ValueError("Expected named channels.")
        regular = type(times) in (range, UniformAxis)
        self._times = times if regular or type(times) is NumericColumn else tuple(times)
        if not self._times:
            raise ValueError("Empty time axis.")
        previous = None
        if regular and times.step <= 0:
            raise ValueError("Times must be strictly increasing.")
        self._integer_axis = not regular or type(times.step) is int
        for i, value in enumerate(() if regular else self._times):
            if i % 4096 == 0:
                _check()
            if not _number(value) or (i and value <= previous):
                raise ValueError("Times must be finite and strictly increasing.")
            if type(value) is not int:
                self._integer_axis = False
            previous = value
        self._breaks = frozenset(breaks)
        if any(type(i) is not int or not 0 < i < len(self._times) for i in self._breaks):
            raise ValueError("Each break identifies the first sample after a gap.")
        self._revision = revision
        self._channels = {}
        self._runs = {}
        for name, row in channels.items():
            values = row if type(row) is NumericColumn else tuple(row)
            if type(name) is not str or not name or len(values) != len(self._times):
                raise ValueError("Expected one value per timestamp and a nonempty channel name.")
            self._channels[name] = values
            self._runs[name, False] = _runs(values, self._breaks, False)
        self._cache = OrderedDict()
        self._limit = cache_points
        self._cached = 0
        self._layout = None
        self._guards = tuple(c._guard for c in (self._times, *self._channels.values())
                             if type(c) is NumericColumn and c._guard is not None)
        self._reservation = None
        if resource_group is not None:
            from ..resources import ResourceGroup, Resources
            if type(resource_group) is not ResourceGroup:
                raise TypeError("Expected a resource group.")
            with resource_group._scope._guard():
                self._reservation = resource_group.reserve(Resources())
                resource_group._scope.own(self)
                for runs in self._runs.values():
                    for run in runs:
                        run.reservation = self._reservation

    @contextmanager
    def _share_columns(self):
        """Share one bounded index layout across batches on the series owner."""
        with ExitStack() as held:
            previous, self._layout = self._layout, {}
            if self._stream is not None:
                self._layout["scratch"] = held
            try:
                yield
            finally:
                self._layout = previous

    def _open(self):
        if not self._times:
            raise ScopeClosed("Time series is closed.")
        for guard in self._guards:
            guard()

    @property
    def times(self):
        self._open()
        return self._times

    @property
    def channels(self):
        self._open()
        return tuple(self._channels)

    @property
    def cached_points(self):
        return self._cached

    def values(self, name):
        self._open()
        return self._channels[name]

    def nearest(self, time):
        """Return the original sample index, choosing the earlier time on a tie."""
        times = self.times
        if not _number(time):
            raise ValueError("Expected a finite time.")
        i = bisect_left(times, time)
        if i and (i == len(times) or time - times[i-1] <= times[i] - time):
            return i - 1
        return i

    def _channel_runs(self, name, positive):
        key = name, positive
        if key not in self._runs:
            self._runs[key] = _runs(self._channels[name], self._breaks, positive)
            for run in self._runs[key]:
                run.reservation = self._reservation
        return self._runs[key]

    def save_extrema(self, name, store, *, positive_only=False):
        """Write one derived numeric index. Keep its returned manifest in trusted storage."""
        from .extrema import save
        return save(self, name, store, positive_only)

    def load_extrema(self, name, store, manifest, *, positive_only=False):
        """Restore all trees for one column from a trusted manifest after complete validation."""
        from .extrema import restore
        restore(self, name, store, manifest, positive_only)

    def prepare_extrema(self, *, channels=None, positive_only=False, endpoints=False):
        """Prebuild wide-bin indexes on the series owner before interactive navigation."""
        self._open()
        if type(positive_only) is not bool or type(endpoints) is not bool:
            raise TypeError("Expected boolean index options.")
        names = self.channels if channels is None else tuple(channels)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate channel.")
        for name in names:
            if name not in self._channels:
                raise KeyError(name)
        _check()
        for name in names:
            row = self._channels[name]
            if self._stream is not None:
                continue  # The writer maintained this index at publication.
            for i, run in enumerate(self._channel_runs(name, positive_only)):
                if i % 256 == 0:
                    _check()
                # The compact endpoint table is for dense block-backed columns only.
                extra = (endpoints and run.endpoints is None and type(row) is NumericColumn
                         and row._size < len(row) and row._identity is not None
                         and run.start == 0 and run.stop == len(row))
                if run.stop - run.start > 2 * _BLOCK and (run.tree is None or extra):
                    run._index(row, extra)
        _check()

    def window(self, start, end, *, width=None, pixel_ratio=1, channels=None, positive_only=False,
               neighbors=False, max_points=1_000_000, aggregation="minmax"):
        """Select inclusive times. Omit width for full detail. Return original coordinates."""
        return self._window(start, end, width=width, pixel_ratio=pixel_ratio, channels=channels,
                            positive_only=positive_only, neighbors=neighbors, max_points=max_points,
                            aggregation=aggregation)

    def _window(self, start, end, *, width, pixel_ratio, channels, positive_only, neighbors,
                max_points, aggregation, previous=None, align_motion=False):
        times = self.times
        _check()
        if aggregation not in ("minmax", "m4"):
            raise ValueError("Expected minmax or m4 display aggregation.")
        m4 = aggregation == "m4"
        if not _number(start) or not _number(end) or start > end:
            raise ValueError("Expected finite ordered time bounds.")
        if width is not None and (not _number(width) or width <= 0):
            raise ValueError("Expected a positive viewport width.")
        if not _number(pixel_ratio) or pixel_ratio <= 0:
            raise ValueError("Expected a positive pixel ratio.")
        if type(max_points) is not int or max_points < 0:
            raise ValueError("Expected a nonnegative point limit.")
        if type(neighbors) is not bool or type(positive_only) is not bool:
            raise TypeError("Expected boolean display options.")
        names = tuple(self._channels if channels is None else channels)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate channel.")
        for name in names:
            if name not in self._channels:
                raise KeyError(name)
        if width is not None and (not _number(width * pixel_ratio) or width * pixel_ratio <= 0):
            raise ValueError("Invalid physical width.")
        pixels = None if width is None else ceil(width * pixel_ratio)
        first = bisect_left(times, start)
        stop = bisect_right(times, end, first)
        layout = self._layout
        if self._stream is not None:
            # One request owns its plan. A preview and the final grid never
            # hold simultaneous grants, even when the channel batch is one.
            key = (start, end, pixels, m4, align_motion)
            curves = {}
            with ExitStack() as local:
                if layout is not None and layout.get("grid") == key:
                    edges, grid, pages = layout["plan"]
                else:
                    held = local if layout is None else layout["scratch"]
                    if layout is not None:
                        layout.pop("grid", None)
                        layout.pop("plan", None)
                        held.close()
                    edges = _edges(times, start, end, first, stop, pixels, m4, self._integer_axis)
                    if align_motion and m4:
                        edges = self._stream._motion_edges(first, edges)
                    grid = self._stream._grid(first, edges) if m4 else None
                    pages = held.enter_context(self._stream._boundaries(
                        first, edges, layout is not None or len(names) > 1))
                    if layout is not None and len(edges) <= 8192:
                        layout["grid"] = key
                        layout["plan"] = edges, grid, pages
                for name in names:
                    curve = self._channels[name].curve(times, first, stop, edges, neighbors,
                                                       max_points, m4, positive_only, grid, pages)
                    max_points -= len(curve.points)
                    curves[name] = curve
            self._open()
            return SeriesWindow(None, first, stop, pixels, MappingProxyType(curves))
        grid = (start, end, pixels, m4)
        edges, shared = (None, None) if not layout else layout.get(grid, (None, None))
        keys = [(name, start, end, pixels, positive_only, neighbors, aggregation) for name in names]
        result = {key[0]: self._cache.get(key) for key in keys}
        todo = [name for name, curve in result.items() if curve is None]
        if todo and edges is None:
            edges = _edges(times, start, end, first, stop, pixels, m4, self._integer_axis)
        bounded = bool(edges) and len(edges) <= 8192
        spans, reused = [], 0
        if todo and bounded and m4 and previous is not None:
            for a, b, same in _overlap(first, edges, previous):
                left = edges[a-1] if a else first
                part = None if same else edges[a:b]
                nodes = None if same else _column_plan(left, part, len(times))
                spans.append((left, edges[b-1], part, nodes))
                if same:
                    reused += b-a

        # Validate all rows before scheduling sparse I/O. Only complete continuous
        # columns can share the same index layout. Gaps keep the run-aware path.
        ready, blocked = {}, {}
        budget = max_points - sum(len(c.points) for c in result.values() if c is not None)
        for name in todo:
            _check()
            row = self._channels[name]
            runs = self._channel_runs(name, positive_only)
            numeric = type(row) is NumericColumn
            contiguous = numeric and not row._shift and row._size >= len(row)
            dense = (bounded and len(runs) == 1 and runs[0].start == 0 and runs[0].stop == len(row)
                     and (not numeric or contiguous or row._identity is not None))
            if dense:
                budget -= len(edges)
                if budget < 0:
                    raise MemoryError("Series window exceeds the point limit.")
                if numeric:
                    if not spans and shared is None:
                        shared = _column_plan(first, edges, len(row))
                    if runs[0].tree is None:
                        wide = any(p and any(p) for _, _, _, p in spans) if spans else any(shared)
                        if wide:
                            runs[0]._index(row)
                    if m4 and not contiguous:
                        row = blocked[name] = _BoundaryValues(row, runs[0].endpoints)
            ready[name] = row, runs, dense
        if budget < 0:
            raise MemoryError("Series window exceeds the point limit.")

        gather = (_gather_edges(blocked, first, edges, neighbors, spans, len(times))
                  if blocked and len(edges) <= 256 else nullcontext())
        with gather:
            for name in names:
                _check()
                curve = result[name]
                if curve is None:
                    row, runs, dense = ready[name]
                    if type(row) is NumericColumn and not row._shift and row._size >= len(row) and (not edges or dense):
                        row = row._block(0)
                    if dense and spans:
                        curve = _incremental_curve(times, row, runs[0], first, edges, neighbors,
                                                   max_points, spans, previous.curves[name])
                        if (metrics := _counters()) is not None:
                            metrics.reused_plot_columns += reused
                    elif dense and type(row) is not tuple:
                        curve = _dense_curve(times, row, runs[0].tree, first, edges, neighbors,
                                             max_points, m4, shared)
                    else:
                        curve = _curve(times, row, runs, first, stop, edges, neighbors, max_points, m4)
                    result[name] = curve
                max_points -= len(curve.points)
                if max_points < 0:
                    raise MemoryError("Series window exceeds the point limit.")
        _check()
        self._open()
        if layout is not None and edges is not None and len(edges) <= 8192:
            layout.clear()
            layout[grid] = edges, shared
        for key in keys:
            curve = result[key[0]]
            cost = max(1, len(curve.points))
            if cost > self._limit:
                continue
            if key in self._cache:
                self._cache.move_to_end(key)
                continue
            while self._cached + cost > self._limit:
                self._cached -= max(1, len(self._cache.popitem(last=False)[1].points))
            self._cache[key] = curve
            self._cached += cost
        grid_edges = edges if m4 and edges and len(edges) <= 8192 else ()
        return SeriesWindow(self._revision, first, stop, pixels, MappingProxyType(result), grid_edges)

    def close(self):
        self._times = ()
        self._stream = None
        self._guards = ()
        self._channels.clear()
        for runs in self._runs.values():
            for run in runs:
                run.release_index()
        self._runs.clear()
        self._breaks = frozenset()
        self._cache.clear()
        self._cached = 0
        if self._reservation is not None:
            self._reservation.close()
        self._release_owner()
