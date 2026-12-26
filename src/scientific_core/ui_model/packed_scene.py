"""Homogeneous, dense occurrence IDs with immutable, lazily decoded batches."""
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from operator import index
from struct import Struct

from .scene import InstanceBatch, SceneInstance, _RECORD, _branch, _check
from ..identity.keys import _check_identifier

_IDS = Struct("<QQ")


@dataclass(frozen=True, slots=True)
class _Rows(Sequence):
    group: tuple
    records: bytes
    ids: bytes

    def __len__(self):
        return len(self.ids) // _IDS.size

    def __getitem__(self, pos):
        if isinstance(pos, slice):
            return tuple(self[i] for i in range(*pos.indices(len(self))))
        pos = index(pos)
        if pos < 0:
            pos += len(self)
        if not 0 <= pos < len(self):
            raise IndexError(pos)
        key, source = _IDS.unpack_from(self.ids, pos * _IDS.size)
        x, y, z, radius = _RECORD.unpack_from(self.records, pos * _RECORD.size)
        return SceneInstance(key, source, *self.group, (x, y, z), radius)


def _leaf(group, records, ids):
    low, high, maximum = [float("inf")] * 3, [-float("inf")] * 3, 0.
    for i, row in enumerate(_RECORD.iter_unpack(records)):
        if not i % 1024:
            _check()
        radius = row[3]
        maximum = max(maximum, radius)
        for axis in range(3):
            low[axis] = min(low[axis], row[axis] - radius)
            high[axis] = max(high[axis], row[axis] + radius)
    if not all(map(isfinite, low + high)):
        raise ValueError("Bounds exceed display precision.")
    rows = _Rows(group, records, ids)
    return InstanceBatch(*group, rows, records, tuple(low), tuple(high), maximum)


def _column(values, formats):
    with memoryview(values) as view:
        if view.ndim != 1 or not view.c_contiguous or view.format not in formats:
            raise TypeError("Expected a flat contiguous native numeric buffer.")
        return memoryview(view.tobytes()).cast(view.format)


class PackedItems:
    def __init__(self, records, sources, group, size):
        for key in group:
            _check_identifier(key, "Template")
        rows = _column(records, ("d", "f"))
        sources = _column(sources, ("Q", "L"))
        if sources.itemsize != 8 or len(rows) != len(sources) * 4:
            raise ValueError("Expected four scalars per unsigned 64-bit source.")
        for i, value in enumerate(rows):
            if not i % 4096:
                _check()
            if not isfinite(value) or (i % 4 == 3 and value <= 0):
                raise ValueError("Invalid compact instance bounds.")
        self.group, self.size = group, size
        self.positions = array("Q", [0]) * len(sources)
        self.batches = []
        self.paths = []
        if sources:
            self.root = self._split(rows, sources, list(range(len(sources))), ())
        else:
            self.root = None

    def _split(self, rows, sources, order, path):
        _check()
        if len(order) <= self.size:
            records = bytearray(len(order) * _RECORD.size)
            ids = bytearray(len(order) * _IDS.size)
            start = len(self.batches) * self.size
            for i, key in enumerate(order):
                if not i % 1024:
                    _check()
                self.positions[key] = start + i
                _RECORD.pack_into(records, i * _RECORD.size, *rows[key*4:key*4+4])
                _IDS.pack_into(ids, i * _IDS.size, key, sources[key])
            leaf = _leaf(self.group, bytes(records), bytes(ids))
            self.batches.append(leaf)
            self.paths.append(path)
            return leaf
        def extent(axis):
            return max(rows[i*4+axis] for i in order) - min(rows[i*4+axis] for i in order)
        axis = max(range(3), key=extent)
        order.sort(key=lambda i: rows[i*4+axis])
        mid = ((len(order) + self.size - 1) // self.size // 2) * self.size
        return _branch(self._split(rows, sources, order[:mid], path + (0,)),
                       self._split(rows, sources, order[mid:], path + (1,)))

    def __contains__(self, key):
        return type(key) is int and 0 <= key < len(self.positions)

    def _locate(self, key):
        if key not in self:
            raise KeyError(key)
        return divmod(self.positions[key], self.size)

    def __getitem__(self, key):
        batch, pos = self._locate(key)
        return self.batches[batch].instances[pos]

    def update(self, replacements):
        changed, keys = {}, set()
        for item in replacements:
            if not len(keys) % 1024:
                _check()
            if (type(item) is not SceneInstance or item.key in keys or item.linear is not None
                    or (item.geometry, item.material) != self.group or type(item.source) is not int
                    or not 0 <= item.source < 2**64):
                raise ValueError("Expected distinct homogeneous replacements with uint64 sources.")
            if any(type(n) is int and abs(n) > 2**53 for n in (*item.center, item.radius)):
                raise ValueError("Integer outside exact compact coordinate range.")
            keys.add(item.key)
            batch, pos = self._locate(item.key)
            if batch not in changed:
                old = self.batches[batch].instances
                changed[batch] = bytearray(old.records), bytearray(old.ids)
            data, ids = changed[batch]
            _RECORD.pack_into(data, pos * _RECORD.size, *item.center, item.radius)
            _IDS.pack_into(ids, pos * _IDS.size, item.key, item.source)
        staged = {}
        root = self.root
        for batch, (records, ids) in changed.items():
            _check()
            leaf = _leaf(self.group, bytes(records), bytes(ids))
            staged[batch] = leaf
            root = _replace(root, self.paths[batch], leaf)
        _check()
        for batch, leaf in staged.items():
            self.batches[batch] = leaf
        self.root = root
        return len(staged)


def _replace(node, path, leaf):
    if not path:
        return leaf
    if path[0]:
        return _branch(node.left, _replace(node.right, path[1:], leaf))
    return _branch(_replace(node.left, path[1:], leaf), node.right)
