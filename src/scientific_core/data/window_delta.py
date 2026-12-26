"""Incremental, packed C-order transfers within one immutable view."""
from contextlib import ExitStack
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING

from ..runtime.diagnostics import _counters
from ..transport.memory import _hold_payload
from .arrays import _checkpoint

if TYPE_CHECKING:
    from .virtual import ArrayWindow


@dataclass(frozen=True, slots=True, eq=False)
class WindowCursor:
    """Opaque client-held position. Never owns the view, source or a previous payload."""
    _owner: object = field(repr=False)
    _selection: tuple[range, ...] = field(repr=False)

    @property
    def shape(self):
        return tuple(map(len, self._selection))

    @property
    def axes(self):
        """Selected sample positions, as compact ranges in output order."""
        return self._selection


@dataclass(frozen=True, slots=True)
class WindowPatch:
    target: tuple[slice, ...]
    window: "ArrayWindow"


@dataclass(frozen=True, slots=True)
class WindowDelta:
    """Copy the overlap once, then apply disjoint packed patches before acknowledgment."""
    previous: WindowCursor | None
    cursor: WindowCursor
    source: tuple[slice, ...]
    target: tuple[slice, ...]
    patches: tuple[WindowPatch, ...]
    item_size: int

    @property
    def transferred_bytes(self):
        return sum(len(p.window.payload) for p in self.patches)

    @property
    def reused_bytes(self):
        return prod(self.cursor.shape) * self.item_size - self.transferred_bytes

    def apply(self, previous=None):
        """Reference reconstruction. The caller owns the old and new window storage."""
        from .virtual import ArrayWindow
        _checkpoint()
        shape = self.cursor.shape
        if self.previous is None:
            data = self.patches[0].window.payload if self.patches else b""
            return ArrayWindow(shape, data, cursor=self.cursor)
        if (type(previous) is not ArrayWindow or previous.cursor is not self.previous
                or previous.shape != self.previous.shape
                or len(previous.payload) != prod(previous.shape) * self.item_size):
            raise ValueError("The base window does not match the acknowledged cursor.")
        if self.cursor is self.previous:
            return previous
        size = prod(shape) * self.item_size
        with _hold_payload(None, 2 * size):
            output = bytearray(size)
            with memoryview(output) as target:
                _copy(previous, self.source, target, shape, self.target, self.item_size)
                for patch in self.patches:
                    _copy(patch.window, _full(patch.window.shape), target, shape, patch.target, self.item_size)
            result = ArrayWindow(shape, bytes(output), cursor=self.cursor)
            _checkpoint()
            return result


def _full(shape):
    return tuple(slice(0, n) for n in shape)


def _copy(window, origin, output, shape, dest, width):
    """Copy contiguous innermost runs. Use O(rank) scratch space."""
    sizes = [s.stop - s.start for s in origin]
    with memoryview(window.payload) as src:
        for i in range(prod(sizes[:-1])):
            if not i % 1024:
                _checkpoint()
            a, b = origin[-1].start, dest[-1].start
            p, q = window.shape[-1], shape[-1]
            row = i
            for k in range(len(shape)-2, -1, -1):
                row, pos = divmod(row, sizes[k])
                a += (origin[k].start + pos) * p
                b += (dest[k].start + pos) * q
                p *= window.shape[k]
                q *= shape[k]
            output[b*width:(b+sizes[-1])*width] = src[a*width:(a+sizes[-1])*width]


def _overlap(old, new):
    source, target = [], []
    for a, b in zip(old, new):
        if a.step != b.step or (b.start - a.start) % a.step:
            return (), ()
        shift = (b.start - a.start) // a.step
        begin, end = max(0, -shift), min(len(b), len(a) - shift)
        if begin >= end:
            return (), ()
        source.append(slice(begin + shift, end + shift))
        target.append(slice(begin, end))
    return tuple(source), tuple(target)


def _edges(shape, overlap):
    # Peel at most two slabs per dimension, shrinking the remaining box.
    box = list(_full(shape))
    if not overlap:
        yield tuple(box)
        return
    for axis, inner in enumerate(overlap):
        if inner.start:
            box[axis] = slice(0, inner.start)
            yield tuple(box)
        if inner.stop < shape[axis]:
            box[axis] = slice(inner.stop, shape[axis])
            yield tuple(box)
        box[axis] = inner


def _subregion(selection, box):
    for axis, cut in zip(selection, box):
        cropped = axis[cut]
        yield range(cropped.start, min(cropped.stop, axis.stop), axis.step)


def _delta(view, selection, previous):
    view._check()
    if previous is not None and (type(previous) is not WindowCursor or previous._owner is not view._identity):
        raise ValueError("Expected an acknowledged cursor of the same view.")
    cursor = WindowCursor(view._identity, selection)
    size = prod(cursor.shape) * view._width
    if size > view._limit:
        raise MemoryError("Virtual window exceeds the output limit.")
    source = target = ()
    # File-backed inputs need fresh integrity checks even on an identical request.
    if previous is not None and all(view._sealed) and size:
        source, target = _overlap(previous._selection, selection)
        if previous._selection == selection:
            cursor = previous
    boxes = tuple(_edges(cursor.shape, target)) if size else ()
    plans = [(box, view._plan(tuple(_subregion(selection, box)))) for box in boxes]
    patches = []
    with ExitStack() as held:
        for i, (box, plan) in enumerate(plans):
            window = view._read(plan, retained=0)
            if i + 1 < len(plans):
                held.enter_context(_hold_payload(view._budget, plan.output_bytes))
            patches.append(WindowPatch(box, window))
        result = WindowDelta(previous if target else None, cursor, source, target, tuple(patches), view._width)
        view._check()
    if (metrics := _counters()) is not None:
        metrics.window_reused_bytes += result.reused_bytes
        metrics.window_update_bytes += result.transferred_bytes
    return result
