"""Revision-pinned, bounded concatenation and permutation of dense array windows."""
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field, replace
from math import prod
from sys import maxsize
from threading import Condition, get_ident

from ..identity import ContentFingerprint, RevisionRef
from ..lifecycle import ScopeClosed, _ScopedView
from ..revisions import ExternalSnapshot
from ..runtime.diagnostics import _phase, _counters
from ..transport.cache import CachePolicy
from ..transport.chunks import ChunkResolver, SealedChunkResolver, SealedDiskResolver
from ..transport.memory import _hold_payload, _read_workspace, _task_memory
from .arrays import ArrayDescriptor, SlicePlan, _axis, _checkpoint
from .array_edit import ArrayDraft
from .semantics import GridSpec, ScientificDataDescriptor, _compatible
from .window_delta import WindowCursor, _delta


@dataclass(frozen=True, slots=True)
class ArraySource:
    ref: RevisionRef
    resolver: ChunkResolver
    descriptor: ArrayDescriptor
    semantics: ScientificDataDescriptor | None = field(default=None, kw_only=True)
    grid: GridSpec | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if (type(self.ref) is not RevisionRef or not isinstance(self.resolver, ChunkResolver)
                or type(self.descriptor) is not ArrayDescriptor):
            raise TypeError("Expected a revision, chunk resolver and array descriptor.")
        if self.semantics is not None and (type(self.semantics) is not ScientificDataDescriptor
                                           or len(self.semantics.axes) != len(self.descriptor.shape)):
            raise ValueError("Scientific axes must match array rank.")
        if self.grid is not None:
            if (type(self.grid) is not GridSpec or self.semantics is None
                    or len(self.grid.coordinates) != len(self.descriptor.shape)
                    or self.ref in self.grid.references or not all(self.descriptor.shape)):
                raise ValueError("Expected one independent vector per nonempty scientific axis.")
            if self.grid.uncertainty is not None and self.semantics.uncertainty is None:
                raise ValueError("Declare the kind of numerical uncertainty.")


def _array_layout(catalog, ref):
    source = catalog._sources.get(ref) if isinstance(catalog, ArrayCatalog) else None
    if source is not None:
        return source.descriptor, source.semantics, source.grid


class ArrayCatalog:
    """A host-selected resolver for project data held in different chunk stores."""

    def __init__(self):
        self._locations = {}
        self._sources = {}

    def add(self, source):
        if type(source) is not ArraySource:
            raise TypeError("Expected ArraySource.")
        if source.ref in self._sources and self._sources[source.ref] != source:
            raise ValueError("Select one array declaration per revision.")
        ref = source.descriptor.content
        if self._locations.setdefault(ref, source.resolver) is not source.resolver:
            raise ValueError("Select one resolver per logical object.")
        self._sources[source.ref] = source

    def source(self, ref):
        """Look up the host's exact declaration, including optional axis labels."""
        return self._sources[ref]

    def _basis(self, sources, revisions):
        """One stable identity for recovery and cache keys, without reading payloads."""
        from hashlib import sha256
        from ..commands import _feed
        from ..project import ProjectConflict

        digest = sha256(b"scientific-core/preview-arrays/1")
        seen = set()
        def order(ref):
            obj = ref.object_id
            return obj.namespace.value if obj.namespace else "", obj.value, ref.revision_id.value

        for ref in sorted(sources, key=order):
            layout = _array_layout(self, ref)
            if layout is None:
                continue
            grid = layout[2]
            for key in (ref, *grid.references) if grid is not None else (ref,):
                if key in seen:
                    continue
                seen.add(key)
                side = _array_layout(self, key)
                if side is None:
                    raise ProjectConflict("An array declaration is missing.")
                _feed(digest, (key, revisions.get(key).snapshot, side))
        return digest.hexdigest() if seen else None

    def _resolve(self, ref):
        try:
            return self._locations[ref]
        except KeyError:
            raise FileNotFoundError("Unregistered array content.") from None

    def verify(self, ref):
        self._resolve(ref).verify(ref)

    def open(self, ref):
        return self._resolve(ref).open(ref)


@dataclass(frozen=True, slots=True)
class WindowPart:
    index: int
    ref: RevisionRef
    region: tuple[slice, ...]
    offset: int
    plan: SlicePlan
    draft_root: ContentFingerprint | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class WindowPlan:
    shape: tuple[int, ...]
    parts: tuple[WindowPart, ...]
    output_bytes: int
    working_bytes: int


@dataclass(frozen=True, slots=True)
class ArrayWindow:
    """Packed C-order bytes. Source identity remains with the underlying revisions."""
    shape: tuple[int, ...]
    payload: bytes
    cursor: WindowCursor | None = field(default=None, compare=False, repr=False, kw_only=True)
    draft_roots: tuple[tuple[int, ContentFingerprint], ...] = field(default=(), kw_only=True)


@dataclass(frozen=True, slots=True, eq=False)
class WindowRequest:
    """Deferred packed-window transform followed by optional repetition along one output axis."""
    source: WindowPlan
    shape: tuple[int, ...]
    output_bytes: int
    working_bytes: int
    repeat: tuple[int, int]
    _view: "VirtualArray" = field(repr=False)
    _drafts: tuple = field(repr=False)
    _transform: Callable | None = field(repr=False)

    def read(self):
        """Read live source blocks and run the host transform once on the compact window."""
        view = self._view
        view._check()
        with _hold_payload(view._budget, self.working_bytes):
            with _task_memory(view._budget, self.source.working_bytes):
                window = view._read_planned(self.source, dict(self._drafts))
            if self._transform is not None and window.payload:
                value = self._transform(window)
                if type(value) is not bytes or len(value) != self.source.output_bytes:
                    raise ValueError("A window transform must return equally sized immutable bytes.")
                window = replace(window, payload=value)
                del value
                view._check()
            axis, factor = self.repeat
            if factor > 1:
                data = bytearray(self.output_bytes)
                if window.payload:
                    stride = prod(window.shape[axis+1:]) * view._width
                    with memoryview(window.payload) as src, memoryview(data) as dst:
                        _repeat(src, dst, stride, factor)
                window = replace(window, shape=self.shape, payload=bytes(data))
            view._check()
            return window


def _repeat(src, dst, stride, factor):
    span = factor * stride
    if span < len(src) // stride:
        # Inner axes with many small elements use strided copies instead of a Python loop per item.
        for lane in range(span):
            _checkpoint()
            dst[lane::span] = src[lane % stride::stride]
        return
    for start in range(0, len(src), stride):
        _checkpoint()
        pos = start * factor
        dst[pos:pos+stride] = src[start:start+stride]
        filled = stride
        while filled < span:
            amount = min(filled, span - filled)
            dst[pos+filled:pos+filled+amount] = dst[pos:pos+amount]
            filled += amount


@dataclass(frozen=True, slots=True)
class WindowUsage:
    windows: int
    readers: int
    retained_bytes: int
    preparations: int
    shared: int


@dataclass(slots=True)
class _Flight:
    readers: int = 0
    producer: int | None = None
    result: ArrayWindow | None = None


def _place(target, packed, order, part, axes, axis, shape, width):
    """Scatter contiguous source rows directly, including interleaved byte lanes."""
    strides = [0] * len(shape)
    stride = width
    for i, size in reversed(tuple(zip(axes, shape))):
        strides[i] = stride
        stride *= size
    base = part.offset * strides[axis]
    dims = tuple(zip(part.plan.shape, strides))
    if order == "C":
        dims = dims[::-1]
    count, step = dims[0]
    row_bytes = count * width
    with memoryview(packed) as source:
        for i in range(len(packed) // row_bytes):
            if i % 1024 == 0:
                _checkpoint()
            ordinal, offset = i, base
            for n, stride in dims[1:]:
                ordinal, digit = divmod(ordinal, n)
                offset += digit * stride
            start = i * row_bytes
            if step == width:
                target[offset:offset+row_bytes] = source[start:start+row_bytes]
            else:
                for lane in range(width):
                    target[offset+lane:offset+lane+step*count:step] = source[start+lane:start+row_bytes:width]


class VirtualArray(_ScopedView):
    """An immutable mapping and one host-defined access domain per instance."""

    def __init__(self, app, sources, *, axis, axes, authorize, max_output_bytes,
                 resource_group=None, block_cache_bytes=0, adaptive_cache=False, _with_grid=False):
        sources = tuple(sources)
        if not sources or any(type(s) is not ArraySource for s in sources):
            raise TypeError("Expected one or more exact array sources.")
        if not callable(authorize):
            raise TypeError("Supply a per-revision access check.")
        if type(max_output_bytes) is not int or not 0 <= max_output_bytes <= maxsize:
            raise ValueError("Invalid output limit.")
        desc = sources[0].descriptor
        rank = len(desc.shape)
        axes = tuple(range(rank)) if axes is None else tuple(axes)
        if (type(axis) is not int or not 0 <= axis < rank or len(axes) != rank
                or any(type(a) is not int for a in axes) or sorted(axes) != list(range(rank))):
            raise ValueError("Expected a concatenation axis and an axis permutation.")
        self._axis, self._axes = axis, axes
        self._sources, self._authorize = sources, authorize
        self._arrays = []
        self._limit = max_output_bytes
        self._condition = Condition()
        self._closed = False
        self._windows = {}
        self._preparations = self._shared = 0
        shape = list(desc.shape)
        shape[axis] = 0
        for index, source in enumerate(sources):
            self._require(source)
            if source.grid is not None and len(sources) > 1 and not _with_grid:
                raise ValueError("Use grid_array to join arrays with coordinates.")
            other = source.descriptor
            if (len(other.shape) != rank or any(other.shape[k] != desc.shape[k] for k in axes if k != axis)
                    or other.dtype != desc.dtype or other.item_size != desc.item_size
                    or other.byte_order != desc.byte_order):
                raise ValueError("Incompatible virtual array inputs.")
            _compatible(sources[0].semantics, source.semantics, index)
            catalog = app.runtime.resolver
            if isinstance(catalog, ArrayCatalog):
                declared = catalog.source(source.ref)
                _compatible(declared.semantics, source.semantics, index)
                if declared.descriptor != source.descriptor or declared.grid != source.grid:
                    raise ValueError("Source layout disagrees with the registered revision.")
            snapshot = app.store.revisions.get(source.ref).snapshot
            if type(snapshot) is not ExternalSnapshot or snapshot.content != other.content:
                raise ValueError("Source does not name this external revision.")
            array = source.resolver.array(other, max_output_bytes=max_output_bytes)
            source.resolver._binding(other.content, array)
            self._arrays.append(array)
            shape[axis] += other.shape[axis]
        if shape[axis] > maxsize:
            raise ValueError("Virtual axis exceeds platform limits.")
        self._shape = tuple(shape[k] for k in axes)
        semantics = sources[0].semantics
        self._semantics = None if semantics is None else replace(semantics, axes=tuple(semantics.axes[k] for k in axes))
        self._width = desc.item_size
        self._budget = self._arrays[0]._store._budget
        if any(a._store._budget is not self._budget for a in self._arrays):
            raise ValueError("All sources must share one memory budget.")
        self._identity = object()
        self._sealed = tuple(type(s.resolver) in (SealedChunkResolver, SealedDiskResolver) for s in sources)
        self._blocks = None
        self._group = resource_group
        self._prefetch = None
        if type(adaptive_cache) is not bool or adaptive_cache and not block_cache_bytes:
            raise ValueError("Adaptive caching requires a positive block cache.")
        self._recent = OrderedDict() if adaptive_cache else None
        if type(block_cache_bytes) is not int or block_cache_bytes < 0:
            raise ValueError("Expected a nonnegative block cache capacity.")
        if resource_group is not None or block_cache_bytes:
            from ..resources import ResourceGroup
            if type(resource_group) is not ResourceGroup or resource_group._host.memory is not self._budget:
                raise ValueError("Block sharing requires a group on the same memory budget.")
            if not any(self._sealed):
                raise ValueError("Block sharing requires at least one sealed generation.")
            self._blocks = resource_group.prepared_cache(block_cache_bytes, authorize=self._authorize_block)

    @property
    def shape(self):
        return self._shape

    @property
    def semantics(self):
        """Optional host declarations, permuted into output axis order."""
        return self._semantics

    def begin_edit(self, index=0):
        """Open a source-local edit that retains this view's access and lifetime checks."""
        self._check()
        if type(index) is not int or not 0 <= index < len(self._arrays):
            raise IndexError("Source index outside view.")
        return ArrayDraft._begin(self._arrays[index], self._check)

    def _edits(self, drafts):
        if drafts is None:
            return {}
        if type(drafts) is not dict:
            raise TypeError("Expected a mapping of source indices to drafts.")
        edits = drafts.copy()
        for index, draft in edits.items():
            if (type(index) is not int or not 0 <= index < len(self._arrays)
                    or type(draft) is not ArrayDraft or draft._array is not self._arrays[index]):
                raise ValueError("Draft does not belong to this view and source.")
        return edits

    @property
    def revisions(self):
        return tuple(s.ref for s in self._sources)

    @property
    def dtype(self):
        return self._sources[0].descriptor.dtype

    @property
    def byte_order(self):
        return self._sources[0].descriptor.byte_order

    def _require(self, source):
        _checkpoint()
        if self._closed:
            raise ScopeClosed("Virtual array is closed.")
        if self._authorize(source.ref) is not True:
            raise PermissionError("Array source access denied.")
        if self._closed:
            raise ScopeClosed("Virtual array is closed.")

    def _check(self):
        if self._blocks is not None:
            self._blocks._open()
        for source, array in zip(self._sources, self._arrays):
            self._require(source)
            source.resolver._binding(source.descriptor.content, array)
        if self._blocks is not None:
            self._blocks._open()
        _checkpoint()

    def _authorize_block(self, key):
        index = int(key.identity)
        source = self._sources[index]
        self._require(source)
        source.resolver._binding(source.descriptor.content, self._arrays[index])
        return True

    @contextmanager
    def _block(self, index, position, *, warming=False):
        from ..resources import PreparedKey, ResourceBusy
        array = self._arrays[index]
        block = array._manifest.blocks[position]
        # A private cache per binding. Even identical contents in another
        # revision, store or access domain cannot provide this grant.
        key = PreparedKey(str(index), self._sources[index].ref.revision_id.value,
                          "decode", "1", block.logical.fingerprint.sha256,
                          block.stored.fingerprint.sha256, block.codec, "local")
        if self._recent is not None:
            # Scans and sparse lookups must not displace a repeatedly used working set.
            with self._condition:
                marker = index, position
                previous = next(reversed(self._recent), None)
                adjacent = previous and previous[0] == index and abs(previous[1] - position) == 1
                seen = marker in self._recent
                promote = seen or (adjacent and self._recent[previous])
                self._recent[marker] = seen or warming
                self._recent.move_to_end(marker)
                if len(self._recent) > 8:
                    self._recent.popitem(last=False)
            # A long sparse scan can roll a still-hot or prefetched block out of
            # the short admission history. Reuse an existing grant in that case.
            if not warming and (not (promote or self._blocks._resident(key))
                                or block.logical.size > self._blocks.cache_bytes
                                or self._group.pressure == "memory"):
                # Distant one-off reads cost more if every seek creates and evicts a map.
                if (previous and not adjacent and not seen
                        and type(self._sources[index].resolver) is SealedDiskResolver
                        and array._manifest.logical.size > array._store.windows.limit):
                    yield array._store.read_block(array._manifest, position, policy=CachePolicy.BYPASS)
                    return
                with array._store._borrow(array._manifest, position, CachePolicy.BYPASS) as data:
                    yield data
                return
        def prepare():
            return array._store.read_block(array._manifest, position, policy=CachePolicy.BYPASS)
        with ExitStack() as held:
            try:
                data = held.enter_context(self._blocks.acquire(key, block.logical.size, prepare, prefetch=warming))
            except ResourceBusy as error:
                if self._recent is None or warming or error.resource != "memory_bytes":
                    raise
                data = held.enter_context(array._store._borrow(array._manifest, position, CachePolicy.BYPASS))
            yield data

    def prefetch(self, queue, task_id, region, *, direction=0, max_blocks=2):
        """Warm selected blocks or adjacent 1D blocks in a managed background job."""
        from ..tasks import TaskManager
        from ..resources import ResourceBusy
        if (self._blocks is None or not self._blocks.cache_bytes or type(queue) is not TaskManager
                or queue._group is None or self._group not in queue._group._path):
            raise ValueError("Use a managed queue below the view's nonempty block cache.")
        if (type(direction) is not int or direction not in (-1, 0, 1)
                or direction and len(self.shape) != 1
                or type(max_blocks) is not int or max_blocks < 1):
            raise ValueError("Expected bounded prefetch and a valid direction.")
        plan = self.plan(region)
        self._prefetch = None
        if not plan.parts or self._group.pressure:
            return None

        def candidates():
            if not direction:
                for part in plan.parts:
                    for pos in part.plan.block_indices:
                        yield part.index, pos
                return
            edge = plan.parts[-1 if direction > 0 else 0]
            i = edge.index
            pos = edge.plan.block_indices[-1 if direction > 0 else 0] + direction
            while 0 <= i < len(self._arrays):
                length = len(self._arrays[i]._manifest.blocks)
                while 0 <= pos < length:
                    yield i, pos
                    pos += direction
                i += direction
                if 0 <= i < len(self._arrays):
                    pos = 0 if direction > 0 else len(self._arrays[i]._manifest.blocks)-1

        selected = []
        room = self._blocks.cache_bytes
        peak = 0
        for i, pos in candidates():
            if not self._sealed[i]:
                continue
            block = self._arrays[i]._manifest.blocks[pos]
            if (block.logical.size > room or block.read_buffer_bytes > queue._group.limits.memory_bytes
                    or block.logical.size + block.read_buffer_bytes > self._group.limits.memory_bytes):
                break
            room -= block.logical.size
            peak = max(peak, block.read_buffer_bytes)
            selected.append((i, pos))
            if len(selected) == max_blocks:
                break
        if not selected:
            return None
        token = object()

        def warm(ctx):
            done = 0
            for i, pos in selected:
                ctx.checkpoint()
                if self._prefetch is not token or self._group.pressure:
                    break
                self._check()
                try:
                    with self._block(i, pos, warming=True):
                        ctx.checkpoint()
                        self._check()
                except ResourceBusy:
                    break
                done += 1
            return done

        self._prefetch = token
        return queue.submit(task_id, warm, workload="background", memory_bytes=peak)

    def block_usage(self):
        """Per-view decoded block grants and hits, or None without a resource group."""
        return self._blocks.usage() if self._blocks is not None else None

    def _selection(self, region):
        if type(region) is not tuple or len(region) != len(self.shape):
            raise ValueError("Expected one slice per output axis.")
        return tuple(_axis(n, s) for n, s in zip(self.shape, region))

    def sample_region(self, region, *, max_shape):
        """Choose a bounded regular sample of existing coordinates without opening blocks."""
        self._check()
        selection = self._selection(region)
        if (type(max_shape) is not tuple or len(max_shape) != len(selection)
                or any(type(n) is not int or n < 1 for n in max_shape)):
            raise ValueError("Expected a positive sample limit per output dimension.")
        result = []
        for span, limit in zip(selection, max_shape):
            factor = max(1, (len(span) + limit - 1) // limit)
            result.append(slice(span.start, span.stop, min(maxsize, span.step * factor)))
        return tuple(result)

    def plan(self, region, *, drafts=None):
        """Return source-local slices and physical block positions without reading payloads."""
        return self._plan(self._selection(region), self._edits(drafts))

    def source_cell(self, index, *, region=None):
        """Locate a cell of a view or sampled window in original array coordinates."""
        self._check()
        if type(index) is not tuple or len(index) != len(self.shape):
            raise ValueError("Expected one index per output axis.")
        spans = tuple(map(range, self.shape)) if region is None else self._selection(region)
        local = [0] * len(index)
        for i, span, axis in zip(index, spans, self._axes):
            if type(i) is not int or not 0 <= i < len(span):
                raise IndexError("Cell outside selected window.")
            local[axis] = span[i]
        for source in self._sources:
            length = source.descriptor.shape[self._axis]
            if local[self._axis] < length:
                self._require(source)
                return source.ref, tuple(local)
            local[self._axis] -= length
        raise IndexError("Cell outside source arrays.")

    def _plan(self, selection, drafts=None):
        self._check()
        shape = tuple(map(len, selection))
        size = prod(shape) * self._width
        if size > self._limit:
            raise MemoryError("Virtual window exceeds the output limit.")
        if not size:
            return WindowPlan(shape, (), 0, 0)
        local = [None] * len(shape)
        for k, span in zip(self._axes, selection):
            local[k] = slice(span.start, span.stop, span.step)
        span = selection[self._axes.index(self._axis)]
        parts = []
        base = 0
        peak = size
        for index, array in enumerate(self._arrays):
            end = base + array.descriptor.shape[self._axis]
            offset = max(0, (base - span.start + span.step - 1) // span.step)
            first = span.start + offset * span.step
            stop = min(end, span.stop)
            if first < stop:
                local[self._axis] = slice(first - base, stop - base, span.step)
                edit = drafts.get(index) if drafts else None
                plan = (edit or array).plan(tuple(local))
                peak = max(peak, plan.working_bytes)
                parts.append(WindowPart(index, self._sources[index].ref, tuple(local), offset, plan,
                                        draft_root=edit.root if edit else None))
            base = end
        return WindowPlan(shape, tuple(parts), size, size + peak)

    def read(self, region, *, drafts=None):
        """Return one independent window. The caller owns the returned bytes."""
        edits = self._edits(drafts)
        plan = self._plan(self._selection(region), edits)
        return self._read_planned(plan, edits)

    def prepare_window(self, region, *, drafts=None, repeat=(0, 1), transform=None, scratch_bytes=0):
        """Plan a lazy local transformation and repeat selected samples without rereading them."""
        if (type(repeat) is not tuple or len(repeat) != 2 or any(type(n) is not int for n in repeat)
                or not 0 <= repeat[0] < len(self.shape) or not 1 <= repeat[1] <= maxsize):
            raise ValueError("Expected an output axis and positive repeat factor.")
        if transform is not None and not callable(transform):
            raise TypeError("Expected a window transform.")
        if type(scratch_bytes) is not int or scratch_bytes < 0 or (scratch_bytes and transform is None):
            raise ValueError("Scratch bytes require a transform and a nonnegative size.")
        edits = self._edits(drafts)
        source = self._plan(self._selection(region), edits)
        axis, factor = repeat
        shape = list(source.shape)
        shape[axis] *= factor
        size = source.output_bytes * factor
        if shape[axis] > maxsize or size > self._limit:
            raise MemoryError("Repeated window exceeds the output limit.")
        peak = source.working_bytes
        if transform is not None and size:
            peak = max(peak, 2 * source.output_bytes + scratch_bytes)
        if factor > 1:
            peak = max(peak, source.output_bytes + 2 * size)
        return WindowRequest(source, tuple(shape), size, peak, repeat, self, tuple(edits.items()), transform)

    def _read_planned(self, plan, edits):
        window = self._read(plan, retained=0, drafts=edits)
        if edits:
            roots = tuple((part.index, part.draft_root) for part in plan.parts if part.draft_root is not None)
            return replace(window, draft_roots=roots)
        return window

    def read_delta(self, region, *, previous=None):
        """Return a complete update relative to an acknowledged cursor of this view."""
        return _delta(self, self._selection(region), previous)

    def _part(self, part, use_cache, drafts):
        array = self._arrays[part.index]
        self._require(self._sources[part.index])
        if part.draft_root is not None:
            return drafts[part.index].read(part.region)
        if use_cache and self._blocks is not None and self._sealed[part.index]:
            return array._read(part.region, lambda i: self._block(part.index, i))
        return array.read(part.region, policy=CachePolicy.BYPASS)

    def _read(self, plan, retained, *, use_cache=True, drafts=None):
        peak = max((part.plan.working_bytes for part in plan.parts), default=0)
        with _phase("virtual_read"), ExitStack() as stack:
            if self._budget is not None:
                stack.enter_context(_read_workspace(self._budget, plan.working_bytes - retained, peak))
            else:
                # A task without a store budget pays for each nested read separately.
                stack.enter_context(_hold_payload(None, plan.output_bytes))
            # Keep the conservative workspace reservation. A single part
            # already in output order can transfer its frozen payload directly.
            if len(plan.parts) == 1:
                part = plan.parts[0]
                order = self._arrays[part.index].descriptor.order
                axes = tuple(range(len(self._axes)))
                if self._axes == (axes if order == "C" else axes[::-1]):
                    result = ArrayWindow(plan.shape, self._part(part, use_cache, drafts).payload)
                    self._check()
                    return result
            target = bytearray(plan.output_bytes)
            with memoryview(target) as output:
                for part in plan.parts:
                    array = self._arrays[part.index]
                    data = self._part(part, use_cache, drafts)
                    _place(output, data.payload, array.descriptor.order, part, self._axes,
                           self._axis, plan.shape, self._width)
                    del data
            if self._budget is None:
                stack.enter_context(_hold_payload(None, plan.output_bytes))
            result = ArrayWindow(plan.shape, bytes(target))
            self._check()
            return result

    def usage(self):
        with self._condition:
            return WindowUsage(len(self._windows), sum(f.readers for f in self._windows.values()),
                               sum(len(f.result.payload) for f in self._windows.values() if f.result is not None),
                               self._preparations, self._shared)

    @contextmanager
    def acquire(self, region):
        """Share a live immutable window. The last reader returns its payload reservation."""
        if self._budget is None:
            raise ValueError("Shared windows require a common MemoryBudget.")
        selection = self._selection(region)
        plan = self._plan(selection)
        with self._condition:
            flight = self._windows.setdefault(selection, _Flight())
            flight.readers += 1
        try:
            result = self._obtain(flight, plan)
            self._check()
            yield result
        finally:
            with self._condition:
                flight.readers -= 1
                if not flight.readers:
                    del self._windows[selection]
                    if flight.result is not None:
                        self._budget._release(len(flight.result.payload))

    def _obtain(self, flight, plan):
        while True:
            _checkpoint()
            with self._condition:
                if self._closed:
                    raise ScopeClosed("Virtual array is closed.")
                if flight.result is not None:
                    self._shared += 1
                    if (metrics := _counters()) is not None:
                        metrics.shared_windows += 1
                    return flight.result
                if flight.producer is None:
                    flight.producer = get_ident()
                    self._preparations += 1
                    break
                if flight.producer == get_ident():
                    raise RuntimeError("Recursive request for a window under preparation.")
                self._condition.wait(.02)
        try:
            if not self._budget._try_acquire(plan.output_bytes):
                raise MemoryError("Insufficient shared budget for retained window.")
            try:
                result = self._read(plan, retained=plan.output_bytes)
            except BaseException:
                self._budget._release(plan.output_bytes)
                raise
            with self._condition:
                flight.result = result
            return result
        finally:
            with self._condition:
                flight.producer = None
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._prefetch = None
            if self._recent is not None:
                self._recent.clear()
            self._condition.notify_all()
        if self._blocks is not None:
            self._blocks.close()
        self._release_owner()
