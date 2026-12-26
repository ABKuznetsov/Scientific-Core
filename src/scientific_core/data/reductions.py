"""Bounded range reductions on one immutable source. All scientific operators belong to the host."""
from contextlib import ExitStack
from dataclasses import dataclass
from functools import reduce
from hashlib import sha256
from itertools import chain
from struct import Struct

from ..resources.prepared import PreparedKey
from ..transport.chunks import _checkpoint

_TILE = 256
_COORDS = Struct(">QQ")
_DOUBLE = Struct(">d")


@dataclass(frozen=True, slots=True)
class ReductionBatch:
    """Detached native int64 or float64 results and work counts for this call."""
    payload: bytes
    format: str
    requested: int
    unique: int
    evaluated: int

    def values(self):
        """Read-only view over detached bytes, independent of the source lease."""
        return memoryview(self.payload).cast(self.format)


def _buffers_size(count):
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative operation count.")
    # Staging and final result, plus one tile before the prepared grant is frozen.
    return (2*count + min(count, _TILE))*8


def _fold(column, start, stop, transforms, combine, initial):
    result = initial
    guarded = column._lease._source._view is not None
    while start < stop:
        offset = (start + column._shift) % column._size
        n = min(stop - start, column._size - offset, 1024)
        block = column._block(start)
        for i in range(offset, offset+n):
            if guarded:
                column._guard()
            value = block[i]
            for transform in transforms:
                value = transform(value)
            result = combine(result, value)
        start += n
    return result


class _End:
    """Detect a transform raising StopIteration, even at the last input sample."""
    __slots__ = ("reached",)

    def __iter__(self):
        self.reached = True
        return iter(())


def _native(block, start, stop, transforms, combine, initial):
    # Built-in iterators fuse the scalar pipeline without a Python loop over stages
    # for every sample. Preserve the left fold, including floating-point ordering.
    if stop == start+1:
        value = block[start]
        for transform in transforms:
            value = transform(value)
        return combine(initial, value)
    with block[start:stop] as samples:
        if not transforms:
            return reduce(combine, samples, initial)
        end = _End()
        end.reached = False
        stream = chain(samples, end)
        try:
            for transform in transforms:
                stream = map(transform, stream)
            result = reduce(combine, stream, initial)
            if not end.reached:
                raise RuntimeError("Transform interrupted a reduction.")
            return result
        finally:
            del stream


def _reduce(source, regions, transforms, combine, initial, fmt, key, authorize, limit):
    from .shared import _buffers
    if type(regions) is not tuple or type(transforms) is not tuple or not callable(combine):
        raise TypeError("Expected a tuple of slices, a tuple of transforms and a reducer.")
    if any(not callable(step) for step in transforms) or type(initial) not in (int, float):
        raise TypeError("Expected pure scalar transforms and a numeric initial value.")
    if type(fmt) is not str or fmt not in ("q", "d") or type(limit) is not int or limit < 1:
        raise ValueError("Expected q or d and a positive operation limit.")
    if len(regions) > limit:
        raise MemoryError("Too many operations in the batch.")
    if key is not None and type(key) is not PreparedKey:
        raise TypeError("Expected an exact PreparedKey.")
    if (key is None and authorize is not None) or (key is not None and not callable(authorize)):
        raise TypeError("Provide both a reusable contract key and an access check, or neither.")

    def check(_=None):
        source._check()
        if key is not None:
            if authorize(key) is not True:
                raise PermissionError("Reduction access denied.")
            source._check()
        return True

    check()
    # Preflight before invoking any host operator. Sort unique intervals for locality,
    # retaining the scatter destinations for duplicates and out-of-order requests.
    order = []
    ordered = True
    previous = (-1,-1)
    for i, region in enumerate(regions):
        if not i % 1024:
            _checkpoint()
        if (type(region) is slice and type(region.start) is int and type(region.stop) is int
                and region.step is None and 0 <= region.start < region.stop <= len(source)):
            pair = region.start, region.stop
        else:
            span = source._span(region)
            pair = span.start, span.stop
        ordered &= pair > previous
        order.append(pair)
        previous = pair
    slots = None
    if not ordered:
        slots = {}
        for i, pair in enumerate(order):
            slots.setdefault(pair, []).append(i)
        order = sorted(slots)
    if not order:
        return ReductionBatch(b"", fmt, 0, 0, 0)
    coverage = right = 0
    for start, stop in order:
        coverage += max(0, stop - max(start, right))
        right = max(right, stop)
    span = range(order[0][0], right)
    writer = Struct("=" + fmt)
    seed = _DOUBLE.pack(initial) if type(initial) is float else initial
    column = None
    evaluated = 0

    with _buffers(source._group, _buffers_size(len(regions))), ExitStack() as held:
        output = bytearray(len(regions)*8)

        def evaluate(tile, target, packed):
            nonlocal column, evaluated
            if column is None:
                column = held.enter_context(source._acquire(span, coverage))
            mapped = column._mapped
            write = writer.pack_into
            origin = span.start
            for j, (a, b) in enumerate(tile):
                if not j % 256:
                    check()
                if mapped is not None and b-a <= 1024:
                    value = _native(mapped, a-origin, b-origin, transforms, combine, initial)
                else:
                    value = _fold(column, a-origin, b-origin, transforms, combine, initial)
                evaluated += 1
                if packed or slots is None:
                    write(target, 8*j, value)
                else:
                    for index in slots[a,b]:
                        write(target, 8*index, value)
            check()

        if key is None:
            evaluate(order, output, False)
        else:
            # Stable tiles limit invalidation to the affected input neighbourhood.
            # The digest binds the complete ordered list of ranges, including ends.
            first = 0
            while first < len(order):
                band = order[first][0] // _TILE
                end = first + 1
                while (end < len(order) and end-first < _TILE
                       and order[end][0] // _TILE == band):
                    end += 1
                tile = order[first:end]
                digest = sha256()
                for pair in tile:
                    digest.update(_COORDS.pack(*pair))
                identity = source._identity, "fold", key, fmt, seed, digest.digest()

                def prepare(tile=tile):
                    buf = bytearray(8*len(tile))
                    evaluate(tile, buf, True)
                    return bytes(buf)

                with source._cache._pool._acquire(identity, len(tile)*8, prepare, check,
                                                   level="derived") as data:
                    if slots is None:
                        output[8*first:8*end] = data
                    else:
                        for j, pair in enumerate(tile):
                            for index in slots[pair]:
                                output[8*index:8*index+8] = data[8*j:8*j+8]
                del data
                first = end
        payload = bytes(output)
        del output
    check()
    return ReductionBatch(payload, fmt, len(regions), len(order), evaluated)
