"""Dense, fixed-width array views over trusted ordered byte manifests."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import accumulate
from math import prod
from sys import maxsize

from ..identity.keys import _check_identifier
from ..identity import RevisionRef
from ..provenance import Binding
from ..runtime.context import _active
from ..runtime.diagnostics import _counters
from ..transport import DataRef
from ..transport.cache import CachePolicy
from ..transport.chunks import ChunkManifest, ChunkStore
from ..transport.memory import _read_workspace, _hold_payload


@dataclass(frozen=True, slots=True)
class ArrayDescriptor:
    """The host defines the meaning of the fixed-width elements in content."""

    content: DataRef
    shape: tuple[int, ...]
    dtype: str
    item_size: int
    order: str = "C"
    byte_order: str = "little"

    def __post_init__(self):
        if type(self.content) is not DataRef:
            raise TypeError("Expected the logical DataRef.")
        if (type(self.shape) is not tuple or not 1 <= len(self.shape) <= 32
                or any(type(n) is not int or not 0 <= n <= maxsize for n in self.shape)):
            raise ValueError("Expected 1 to 32 nonnegative integer dimensions.")
        _check_identifier(self.dtype, "Element type")
        if type(self.item_size) is not int or not 1 <= self.item_size <= maxsize:
            raise ValueError("Expected a positive element size.")
        if type(self.order) is not str or self.order not in ("C", "F"):
            raise ValueError("Expected C or F element order.")
        if type(self.byte_order) is not str or self.byte_order not in ("little", "big", "opaque"):
            raise ValueError("Unknown byte order.")
        if self.content.size != prod(self.shape) * self.item_size or self.content.size > maxsize:
            raise ValueError("Array shape and element size disagree with the logical byte length.")


@dataclass(frozen=True, slots=True)
class SlicePlan:
    """Required block positions and cold-read payload costs, before cache lookup."""

    shape: tuple[int, ...]
    block_indices: tuple[int, ...]
    output_bytes: int
    decoded_bytes: int
    stored_bytes: int
    working_bytes: int


@dataclass(frozen=True, slots=True)
class ArraySlice:
    """Packed bytes in source element and byte order. No conversion is performed."""

    source: ArrayDescriptor
    shape: tuple[int, ...]
    payload: bytes


def _axis(extent, selection):
    if type(selection) is not slice:
        raise ValueError("Expected one slice per axis.")
    start = 0 if selection.start is None else selection.start
    stop = extent if selection.stop is None else selection.stop
    step = 1 if selection.step is None else selection.step
    if (type(start) is not int or type(stop) is not int or type(step) is not int
            or not 0 <= start <= stop <= extent or not 1 <= step <= maxsize):
        raise ValueError("Expected in-bounds half-open slices with a positive step.")
    return range(start, stop, step)


@dataclass(frozen=True, slots=True)
class _Runs:
    """Ordered contiguous byte runs. Represent a large strided view in O(rank) space."""

    base: int
    width: int
    count: int
    strides: tuple[tuple[int, int], ...]

    def offset(self, ordinal):
        position = self.base
        for count, stride in self.strides:
            ordinal, digit = divmod(ordinal, count)
            position += digit * stride
        return position

    def intersections(self, ends):
        """For each touched block, yield the intersecting half-open range of run IDs."""
        ids = range(self.count)
        first = 0
        index = bisect_right(ends, self.base)
        while first < self.count:
            end = ends[index]
            stop = bisect_left(ids, end, lo=first + 1, key=self.offset)
            yield index, first, stop
            if self.offset(stop - 1) + self.width > end:
                # The last run continues into the next block, even inside an element.
                first = stop - 1
                index += 1
            else:
                first = stop
                if first < self.count:
                    index = bisect_right(ends, self.offset(first), lo=index + 1)


def _runs(descriptor, axes, output_bytes):
    # Fastest axis first. Collapse complete inner dimensions into contiguous copies.
    pairs = tuple(zip(descriptor.shape, axes))
    stride = width = descriptor.item_size
    base = 0
    strides = []
    for extent, axis in (reversed(pairs) if descriptor.order == "C" else pairs):
        base += axis.start * stride
        if len(axis) > 1:
            if axis.step * stride == width:
                width *= len(axis)
            else:
                strides.append((len(axis), axis.step * stride))
        stride *= extent
    return _Runs(base, width, output_bytes // width, tuple(strides))


def _checkpoint():
    context = _active.get()
    if context is not None:
        context.checkpoint()


class ChunkedArray:
    """Read-only dense view. The host chooses the manifest and maximum output size."""

    def __init__(self, store: ChunkStore, manifest: ChunkManifest, descriptor: ArrayDescriptor,
                 *, max_output_bytes=64 * 1024**2):
        if not isinstance(store, ChunkStore) or type(descriptor) is not ArrayDescriptor:
            raise TypeError("Expected a ChunkStore and an ArrayDescriptor.")
        store._validate(manifest)
        if descriptor.content != manifest.logical:
            raise ValueError("Array and manifest name different logical objects.")
        if type(max_output_bytes) is not int or not 0 <= max_output_bytes <= maxsize:
            raise ValueError("Expected a nonnegative byte limit.")
        self._store = store
        self._manifest = manifest
        self._verified_manifest = None
        self._descriptor = descriptor
        self._limit = max_output_bytes
        self._ends = tuple(accumulate(b.logical.size for b in manifest.blocks))

    @property
    def descriptor(self):
        return self._descriptor

    def _plan(self, region, *, block_at=None):
        _checkpoint()
        self._store._validate(self._manifest)
        desc = self.descriptor
        if type(region) is not tuple or len(region) != len(desc.shape):
            raise ValueError("Expected a tuple with one slice per dimension.")
        axes = tuple(_axis(n, s) for n, s in zip(desc.shape, region))
        shape = tuple(map(len, axes))
        size = prod(shape) * desc.item_size
        if size > self._limit:
            raise MemoryError("Slice exceeds the configured output limit.")
        runs = _runs(desc, axes, size)
        indices = []
        decoded = stored = peak = 0
        for index, _, _ in runs.intersections(self._ends):
            _checkpoint()
            block = self._manifest.blocks[index] if block_at is None else block_at(index)
            self._store._validate_block(block)
            indices.append(index)
            decoded += block.logical.size
            stored += block.stored.size
            peak = max(peak, block.read_buffer_bytes)
        # Discard the last block before freezing the staging buffer into bytes.
        return SlicePlan(shape, tuple(indices), size, decoded, stored, size + max(size, peak)), runs, peak

    def plan(self, region):
        """Validate all axes and touched blocks without opening files or probing the cache."""
        return self._plan(region)[0]

    def begin_edit(self):
        """Index an immutable base for repeated local edits and one strict final scan."""
        from .array_edit import ArrayDraft
        return ArrayDraft._begin(self)

    def _overlay(self, index, runs, first, stop, payload, data):
        base = self._ends[index - 1] if index else 0
        target = bytearray(data)
        copied = len(data)
        with memoryview(payload) as source:
            for ordinal in range(first, stop):
                if ordinal % 1024 == 0:
                    _checkpoint()
                pos = runs.offset(ordinal)
                left, right = max(pos, base), min(pos + runs.width, self._ends[index])
                src = ordinal * runs.width + left - pos
                target[left-base:right-base] = source[src:src+right-left]
                copied += right - left
        if (metrics := _counters()) is not None:
            metrics.patch_copy_bytes += copied
        return target

    def patched(self, region, payload):
        """Return a new descriptor and manifest, writing only changed file-backed blocks."""
        if type(self._store) is not ChunkStore:
            raise TypeError("Only a writable file-backed ChunkStore can stage an edit.")
        plan, runs, _ = self._plan(region)
        if type(payload) is not bytes or len(payload) != plan.output_bytes:
            raise ValueError("Expected exactly the packed replacement bytes.")
        edits = {i: (first, stop) for i, first, stop in runs.intersections(self._ends)}
        entries = list(self._manifest.blocks)
        old, new = sha256(), None
        metrics = _counters()
        for i, block in enumerate(self._manifest.blocks):
            _checkpoint()
            data = self._store.read_block(self._manifest, i, policy=CachePolicy.BYPASS)
            if metrics is not None:
                metrics.logical_hash_bytes += len(data)
            if i not in edits:
                old.update(data)
                if new is not None:
                    new.update(data)
                    if metrics is not None:
                        metrics.logical_hash_bytes += len(data)
                del data
                continue
            with _hold_payload(self._store._budget, 3 * len(data) + block.stored.size):
                target = self._overlay(i, runs, *edits[i], payload, data)
                if target != data:
                    # The verified prefix is identical. Fork SHA-256 only at the first difference.
                    if new is None:
                        new = old.copy()
                    entries[i] = self._store.write((bytes(target),), codec=block.codec).blocks[0]
                    if metrics is not None:
                        metrics.patch_copy_bytes += len(target)
                old.update(data)
                if new is not None:
                    new.update(target)
                    if metrics is not None:
                        metrics.logical_hash_bytes += len(target)
                del data, target
        if old.hexdigest() != self.descriptor.content.fingerprint.sha256:
            raise ValueError("Source logical array digest mismatch.")
        _checkpoint()
        if new is None:
            return self.descriptor, self._manifest
        content = self.descriptor.content
        updated = replace(content, fingerprint=replace(content.fingerprint, sha256=new.hexdigest()))
        return replace(self.descriptor, content=updated), ChunkManifest(updated, tuple(entries))

    def read(self, region, *, policy=CachePolicy.SEQUENTIAL):
        """Return a complete immutable slice or raise before exposing any payload."""
        if type(policy) is not CachePolicy:
            raise TypeError("Expected CachePolicy.")
        return self._read(region, lambda i: self._store._borrow(self._manifest, i, policy))

    def read_many(self, regions, *, policy=CachePolicy.SEQUENTIAL):
        """Gather slices in request order, with this array's output limit on the batch."""
        return read_many(((self, region) for region in regions), policy=policy,
                         max_output_bytes=self._limit)

    def _read(self, region, acquire):
        """A trusted virtual view can hold one verified block through the copy."""
        shape, payload = self._packed(region, acquire)
        return ArraySlice(self.descriptor, shape, payload)

    def _packed(self, region, acquire, *, block_at=None):
        plan, runs, peak = self._plan(region, block_at=block_at)
        with _read_workspace(self._store._budget, plan.working_bytes, peak):
            _checkpoint()
            target = bytearray(plan.output_bytes)
            with memoryview(target) as output:
                for index, first, stop in runs.intersections(self._ends):
                    _checkpoint()
                    with acquire(index) as block, memoryview(block) as data:
                        _checkpoint()
                        self._copy_runs(output, data, runs, index, first, stop)
                    del block
            _checkpoint()
            if block_at is None and plan.output_bytes == self.descriptor.content.size:
                if sha256(target).hexdigest() != self.descriptor.content.fingerprint.sha256:
                    raise ValueError("Logical array digest mismatch.")
            result = plan.shape, bytes(target)
            del target
            _checkpoint()
            self._store._validate(self._manifest)
            metrics = _counters()
            if metrics is not None:
                metrics.packed_bytes += plan.output_bytes
            return result

    def _copy_runs(self, output, data, runs, index, first, stop):
        base = self._ends[index - 1] if index else 0
        end = self._ends[index]
        for ordinal in range(first, stop):
            if ordinal % 1024 == 0:
                _checkpoint()
            pos = runs.offset(ordinal)
            left = max(pos, base)
            right = min(pos + runs.width, end)
            dest = ordinal * runs.width + left - pos
            output[dest:dest + right - left] = data[left - base:right - base]


def read_many(requests, *, policy=CachePolicy.SEQUENTIAL, max_output_bytes=64 << 20):
    """Gather (ChunkedArray, region) pairs in one store. Publish only a complete tuple."""
    if type(policy) is not CachePolicy:
        raise TypeError("Expected CachePolicy.")
    if type(max_output_bytes) is not int or not 0 <= max_output_bytes <= maxsize:
        raise ValueError("Invalid batch output limit.")
    store = None
    plans, blocks, order, known, per_array = [], {}, [], {}, {}
    requested = total = staged = largest = peak = uses = 0
    for array, region in requests:
        _checkpoint()
        if type(array) is not ChunkedArray:
            raise TypeError("Expected dense array views.")
        if store is None:
            store = array._store
        if array._store is not store:
            raise ValueError("Batch reads require one common store.")
        plan, runs, workspace = array._plan(region)
        requested += plan.output_bytes
        per_array[array] = per_array.get(array, 0) + plan.output_bytes
        if requested > max_output_bytes or per_array[array] > array._limit:
            raise MemoryError("Batch exceeds the configured output limit.")
        key = array, plan.shape, runs
        if key in known:
            order.append(known[key])
            continue
        slot = known[key] = len(plans)
        order.append(slot)
        direct = runs.count == 1 and len(plan.block_indices) == 1
        plans.append((array, plan, runs, direct))
        total += plan.output_bytes
        if not direct:
            staged += plan.output_bytes
            largest = max(largest, plan.output_bytes)
        peak = max(peak, workspace)
        hits = ((plan.block_indices[0], 0, 1),) if direct else runs.intersections(array._ends)
        for index, first, stop in hits:
            _checkpoint()
            # Logical AND physical identity, including codec, inside one store.
            ref = array._manifest.blocks[index]
            blocks.setdefault(ref, []).append((slot, index, first, stop))
            uses += 1
    if not order:
        return ()
    # All targets coexist, then each frozen result replaces its mutable target.
    with _read_workspace(store._budget, total + max(peak, largest), peak):
        _checkpoint()
        targets = [None if direct else bytearray(plan.output_bytes) for _, plan, _, direct in plans]
        for consumers in blocks.values():
            _checkpoint()
            slot, index, _, _ = consumers[0]
            with store._borrow(plans[slot][0]._manifest, index, policy) as block, memoryview(block) as data:
                for slot, index, first, stop in consumers:
                    _checkpoint()
                    array, _, runs, direct = plans[slot]
                    if direct:
                        offset = runs.base - (array._ends[index-1] if index else 0)
                        targets[slot] = bytes(data[offset:offset+runs.width])
                    else:
                        array._copy_runs(targets[slot], data, runs, index, first, stop)
            del block
        for slot, (array, plan, _, _) in enumerate(plans):
            _checkpoint()
            desc = array.descriptor
            if plan.output_bytes == desc.content.size:
                if sha256(targets[slot]).hexdigest() != desc.content.fingerprint.sha256:
                    raise ValueError("Logical array digest mismatch.")
            targets[slot] = ArraySlice(desc, plan.shape, bytes(targets[slot]))
        for array in per_array:
            store._validate(array._manifest)
        result = tuple(targets[i] for i in order)
        _checkpoint()
        if (metrics := _counters()) is not None:
            metrics.packed_bytes += total
            metrics.batch_requests += len(order)
            metrics.batch_block_uses += uses
            metrics.batch_unique_blocks += len(blocks)
            metrics.batch_staging_bytes += staged
            metrics.batch_copy_bytes += total + staged
        return result


@dataclass(frozen=True, slots=True)
class ArrayRegion:
    """Host instruction for one exact input of LocalRuntime.prepare_slices."""

    binding: Binding
    array: ChunkedArray
    region: tuple[slice, ...]

    def __post_init__(self):
        if type(self.binding) is not Binding or type(self.array) is not ChunkedArray:
            raise TypeError("Expected a binding and a dense array view.")
        shape = self.array.descriptor.shape
        if type(self.region) is not tuple or len(self.region) != len(shape):
            raise ValueError("Expected one slice per axis.")
        axes = tuple(_axis(n, s) for n, s in zip(shape, self.region))
        object.__setattr__(self, "region", tuple(slice(a.start, a.stop, a.step) for a in axes))


@dataclass(frozen=True, slots=True)
class SlicedInput:
    """The method gets only the selected, packed bytes for this revision."""

    ref: RevisionRef
    region: tuple[slice, ...]
    part: ArraySlice
