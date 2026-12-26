"""Group-owned grants of exact numeric input and separately keyed derived bytes."""
from array import array
from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
import sys
from time import perf_counter_ns
from weakref import ref

from .arrays import ArrayDescriptor, _axis
from .series import NumericColumn, _BLOCK, _Run
from .virtual import VirtualArray
from ..lifecycle import ScopeClosed
from ..resources.budget import Resources
from ..resources.prepared import PreparedCache, PreparedKey, PreparedUsage
from ..transport.cache import CachePolicy
from ..transport.chunks import SealedDiskResolver, SealedChunkResolver, _checkpoint
from ..transport.memory import _allocation, _hold_payload, _task_memory


@dataclass(frozen=True, slots=True)
class DataCacheUsage:
    prepared: PreparedUsage
    mapped_bytes: int
    mapped_readers: int
    mapping_checks: int
    mapping_hits: int
    mapping_fallbacks: int
    mapping_wait_ns: int
    block_reads: int
    stored_bytes: int


@dataclass(slots=True)
class _Mapping:
    held: ExitStack = field(default_factory=ExitStack)
    readers: int = 1
    waiting: int = 0
    data: memoryview | None = None


@dataclass(frozen=True, slots=True)
class _Index:
    """Only trusted Core readers see these native arrays. They are frozen after the build."""
    tree: object
    ends: array | None

    def __len__(self):
        fields = self.tree._indices, self.tree._values, self.ends
        return sum(len(a) * a.itemsize for a in fields if a is not None)


class DataCache:
    """One bounded pool for a group. The host chooses each immutable access domain."""

    def __init__(self, group, max_bytes):
        self._group = group
        self._pool = PreparedCache(group, max_bytes, lambda _: False)
        self._condition = self._pool._condition
        self._maps = {}
        self._recent = OrderedDict()
        self._checks = self._hits = self._fallbacks = self._wait = 0
        self._reads = self._stored = 0

    def bind(self, source, descriptor=None, *, format="d", block_size=None):
        """Bind a sealed resolver and descriptor, or one revocable 1D VirtualArray."""
        return SharedColumn(self, source, descriptor, format, block_size)

    def usage(self):
        with self._condition:
            live = [m for m in self._maps.values() if m.data is not None]
            return DataCacheUsage(self._pool.usage(), sum(len(m.data) for m in live),
                                  sum(m.readers for m in live), self._checks, self._hits,
                                  self._fallbacks, self._wait, self._reads, self._stored)

    def resize(self, max_bytes):
        """Limit idle RAM. Existing readers keep their reservations."""
        self._pool.resize(max_bytes)

    def close(self):
        with self._condition:
            self._pool.close()
            self._recent.clear()

    def _admit(self, key, dense):
        # A long scan larger than the pool cannot evict a hot working set on first touch.
        with self._condition:
            seen = key in self._recent
            self._recent[key] = None
            self._recent.move_to_end(key)
            if len(self._recent) > 64:
                self._recent.popitem(last=False)
            return dense or seen

    @contextmanager
    def _mapping(self, source, dense):
        """Pin and verify once for overlapping readers. Never hash under the ledger lock."""
        key = source._map_key
        owner = False
        while True:
            _checkpoint()
            with ExitStack() as abort, self._condition:
                self._pool._open()
                flight = self._maps.get(key)
                if self._group.pressure == "memory":
                    flight = None
                    break
                if flight is None:
                    if dense:
                        flight = self._maps[key] = _Mapping()
                        owner = True
                    break
                if flight.data is not None:
                    flight.readers += 1
                    self._hits += 1
                    break
                start = perf_counter_ns()
                flight.waiting += 1
                try:
                    self._condition.wait(.025)
                except BaseException:
                    if flight.data is not None:
                        # Closing a map takes the resolver lock before the ledger lock.
                        abort.callback(self._unmap, key, flight)
                    raise
                finally:
                    flight.waiting -= 1
                    self._wait += perf_counter_ns() - start
                if flight.data is not None:
                    self._hits += 1
                    break
        if flight is None:
            yield None
            return
        try:
            if owner:
                try:
                    raw = flight.held.enter_context(source._resolver._raw_column(source._desc.content))
                except BufferError:
                    with self._condition:
                        self._fallbacks += 1
                else:
                    source._check()
                    with self._condition:
                        self._pool._open()
                        flight.data = raw
                        flight.readers += flight.waiting
                        self._checks += 1
                        self._condition.notify_all()
                if flight.data is None:
                    # Do not keep block readers waiting for a map that could not be opened.
                    with self._condition:
                        del self._maps[key]
                        self._condition.notify_all()
                    flight = None
                    yield None
                    return
            source._check()
            yield flight.data
        finally:
            if flight is not None:
                self._unmap(key, flight)

    def _unmap(self, key, flight):
        with self._condition:
            flight.readers -= 1
            if flight.readers:
                return
            del self._maps[key]
            self._condition.notify_all()
        flight.held.close()


@contextmanager
def _buffers(group, size):
    """Reserve working bytes without replacing the caller's remaining task allowance."""
    budget = group._host.memory
    task = _allocation.get()
    if task is not None and task.budget is budget:
        with task.reserve(size):
            yield
        return
    request = Resources(memory_bytes=size)
    with _hold_payload(None, size):
        group._host._change(group, request)
        try:
            yield
        finally:
            group._host._change(None, Resources(), source=group, previous=request)


class SharedColumn:
    """Share a binding, opening a separate short-lived numeric cursor per consumer."""

    def __init__(self, cache, source, descriptor, format, block_size):
        self._cache = cache
        self._group = cache._group
        cache._pool._open()
        self._view = self._resolver = self._map_key = None
        if type(source) is VirtualArray:
            if descriptor is not None or not all(source._sealed):
                raise ValueError("A virtual column requires sealed inputs and its own descriptor.")
            source._check()
            self._view = source
            arrays = source._arrays
            descriptor = arrays[0].descriptor
            shape = source.shape
            domain = source._identity
        elif type(source) in (SealedDiskResolver, SealedChunkResolver) and type(descriptor) is ArrayDescriptor:
            self._resolver = source
            arrays = (source.array(descriptor),)
            source._binding(descriptor.content, arrays[0])
            shape = descriptor.shape
            domain = ref(source), descriptor
        else:
            raise TypeError("Expected a sealed resolver with descriptor or a virtual array.")
        if (len(shape) != 1 or not shape[0] or type(format) is not str or format not in ("d", "f", "q", "i")
                or descriptor.item_size != array(format).itemsize or descriptor.byte_order == "opaque"):
            raise ValueError("Expected a nonempty 1D array with known byte order and matching numeric width.")
        if any(a._store._budget is not self._group._host.memory or
               getattr(a._store, "group", self._group) is not self._group for a in arrays):
            raise ValueError("Use the owning resource group for all sealed inputs.")
        if self._view is not None and source._group not in (None, self._group):
            raise ValueError("Use the virtual array's resource group.")
        self._array = arrays[0]
        self._desc = descriptor
        self._format = format
        self._width = descriptor.item_size
        self._length = shape[0]
        self._native = descriptor.byte_order == sys.byteorder
        blocks = self._array._manifest.blocks
        limit = min(self._group.limits.memory_bytes, source._limit if self._view else self._array._limit)
        if block_size is None:
            first = blocks[0].logical.size
            preferred = first // self._width if not first % self._width else 8192
            block_size = min(preferred, limit // self._width)
        if type(block_size) is not int or not 1 <= block_size <= limit // self._width:
            raise ValueError("A numeric block must fit the output and group limits.")
        self._size = block_size
        self._identity = domain, format, block_size
        self._aligned = (not self._view and all(
            b.logical.size == self._width * block_size for b in blocks[:-1])
            and blocks[-1].logical.size <= self._width * block_size)
        if (type(source) is SealedDiskResolver and self._native
                and descriptor.content.size <= self._array._store.windows.limit
                and all(b.codec == "raw" for b in blocks)):
            self._map_key = ref(source), descriptor.content

    def __len__(self):
        return self._length

    def _check(self):
        self._cache._pool._open()
        if self._view is not None:
            self._view._check()
        else:
            self._array._store._require_open()
            _checkpoint()
        return True

    def _span(self, region):
        span = _axis(self._length, region)
        if not span or span.step != 1:
            raise ValueError("Expected a nonempty contiguous interval.")
        return span

    def _plan(self, start):
        stop = min(start + self._size, self._length)
        size = (stop - start) * self._width
        if self._aligned:
            block = self._array._manifest.blocks[start // self._size]
            peak, stored = block.read_buffer_bytes, block.stored.size
        elif self._view is not None:
            plan = self._view.plan((slice(start, stop),))
            peak, stored = plan.working_bytes, sum(p.plan.stored_bytes for p in plan.parts)
        else:
            plan = self._array.plan((slice(start, stop),))
            peak, stored = plan.working_bytes, plan.stored_bytes
        return size, max(peak, 2 * size if not self._native else 0), stored

    def _load(self, start, peak, stored, sparse):
        a = self._array
        with _buffers(self._group, peak), _task_memory(self._group._host.memory, peak):
            if self._aligned:
                i = start // self._size
                if sparse or self._group.pressure == "memory":
                    data = a._store.read_block(a._manifest, i, policy=CachePolicy.BYPASS)
                else:
                    with a._store._borrow(a._manifest, i, CachePolicy.BYPASS) as raw:
                        data = bytes(raw)
            else:
                region = (slice(start, min(self._length, start + self._size)),)
                if self._view is None:
                    data = a.read(region, policy=CachePolicy.BYPASS).payload
                else:
                    plan = self._view.plan(region)
                    data = self._view._read(plan, retained=0, use_cache=False).payload
            if not self._native:
                values = array(self._format)
                values.frombytes(data)
                values.byteswap()
                data = values.tobytes()
            with self._cache._condition:
                self._cache._reads += 1
                self._cache._stored += stored
            return data

    def _block(self, start, *, dense, warm=False, scan=True):
        key = self._identity, "input", start
        size, peak, stored = self._plan(start)
        keep = warm or self._cache._admit(key, dense and scan)
        return self._cache._pool._acquire(
            key, size, lambda: self._load(start, peak, stored, not scan),
            lambda _: self._check(), prefetch=warm, retain=keep, level="input", input_bytes=stored)

    def _starts(self, region):
        span = self._span(region)
        return range(span.start - span.start % self._size, span.stop, self._size)

    def working_bytes(self, region=slice(None), *, operations=0):
        """Cold peak for one reader's task. Shared pins are charged separately to the group."""
        from .reductions import _buffers_size
        self._check()
        return _buffers_size(operations) + max(self._plan(start)[1] for start in self._starts(region))

    def reduce_many(self, regions, *, transforms=(), combine, initial, result_format,
                    key=None, authorize=None, max_operations=100_000):
        """Fuse pure scalar steps and a left fold over exact ranges, returning packed results in order."""
        from .reductions import _reduce
        return _reduce(self, regions, transforms, combine, initial, result_format,
                       key, authorize, max_operations)

    def prefetch(self, queue, task_id, region, *, max_blocks=2):
        """Warm missing native blocks in a background grant below the same owner."""
        from ..tasks import TaskManager
        from ..resources import ResourceBusy
        if (type(queue) is not TaskManager or queue._group is None
                or self._group not in queue._group._path or type(max_blocks) is not int or max_blocks < 1):
            raise ValueError("Expected a managed child queue and a positive block count.")
        self._check()
        starts = self._starts(region)
        room = self._cache._pool.cache_bytes
        peak = 0
        selected = []
        if self._group.pressure or not room:
            return None
        with self._cache._condition:
            if self._map_key in self._cache._maps:
                return None
        for start in starts[:max_blocks]:
            if self._cache._pool._resident((self._identity, "input", start)):
                continue
            size, need, _ = self._plan(start)
            if (size > room or need > queue._group.limits.memory_bytes
                    or need + size > self._group.limits.memory_bytes):
                break
            room -= size
            peak = max(need, peak)
            selected.append(start)
        if not selected:
            return None

        def warm(ctx):
            count = 0
            for start in selected:
                ctx.checkpoint()
                if self._group.pressure:
                    break
                try:
                    with self._block(start, dense=True, warm=True):
                        ctx.checkpoint()
                except ResourceBusy:
                    break
                count += 1
            return count

        return queue.submit(task_id, warm, workload="background", memory_bytes=peak)

    def _index_identity(self, digest, span):
        if len(span) != len(self):
            digest.update(b"range" + span.start.to_bytes(8, "big") + span.stop.to_bytes(8, "big"))
        digest.update(b"sealed" + self._desc.byte_order.encode())
        for a in self._view._arrays if self._view else (self._array,):
            digest.update(bytes.fromhex(a._manifest._digest()))

    def acquire(self, region=slice(None)):
        """Lease exact values in an interval. Dense native scans can share one verified map."""
        span = self._span(region)
        return self._acquire(span, len(span))

    @contextmanager
    def _acquire(self, span, coverage):
        self._check()
        with ExitStack() as held:
            raw = None
            if self._map_key is not None:
                raw = held.enter_context(self._cache._mapping(self, 2 * coverage >= len(self)))
            cursor = _Cursor(self, span, coverage)
            column = NumericColumn(len(span), self._load, format=self._format,
                                   block_size=self._size if raw is None else len(span))
            column._guard = cursor.check
            column._lease = cursor
            column._identity = lambda digest: self._index_identity(digest, span)
            if raw is None:
                column._shift = span.start % self._size
            else:
                part = held.enter_context(raw[span.start*self._width:span.stop*self._width])
                column._mapped = held.enter_context(part.cast(self._format))
            held.callback(cursor.close)
            cursor.check()
            try:
                yield column
            finally:
                column._mapped = None

    @contextmanager
    def derive(self, key, size, prepare, *, authorize, kind="compute", retain=True):
        """Grant a host-defined immutable result in a namespace separate from exact inputs."""
        if type(key) is not PreparedKey or not callable(authorize) or not callable(prepare):
            raise TypeError("Expected a prepared key, access predicate and byte builder.")
        if type(kind) is not str or kind not in ("compute", "index", "display") or type(retain) is not bool:
            raise ValueError("Invalid representation or retention policy.")

        def check(_):
            return self._check() and authorize(key) is True and self._check()

        with self._cache._pool._acquire((self._identity, kind, key), size, prepare, check,
                                        retain=retain, level="derived") as data:
            yield data


class _Cursor:
    """One current native block per consumer. A second cursor pins the same bytes."""

    def __init__(self, source, span, coverage):
        self._source = source
        self._span = span
        self._indexes = {}
        self._base = span.start - span.start % source._size
        self._closed = False
        self._held = ExitStack()
        self._block = self._start = None
        self._scan = coverage >= min(source._size, len(source))
        self._fits = coverage * source._width <= source._cache._pool.cache_bytes

    def check(self):
        if self._closed:
            raise ScopeClosed("Column lease expired.")
        self._source._check()

    def block(self, position):
        source = self._source
        start = self._base + position - position % source._size
        if start != self._start:
            self._release()
            with ExitStack() as stack:
                data = stack.enter_context(source._block(start, dense=self._fits, scan=self._scan))
                native = stack.enter_context(memoryview(data).cast(source._format))
                self._block = stack.enter_context(native[:self._span.stop-start])
                self._held = stack.pop_all()
                self._start = start
        return self._block

    def iterate(self, column):
        source = self._source
        if source._view is not None:
            # A consumer may lose revision access while the iterator is suspended.
            for i in range(len(column)):
                yield column[i]
            return
        store, pool = source._array._store, source._cache._pool
        group = source._group
        i = 0
        while i < len(column):
            block = column._block(i)
            offset = (i + column._shift) % column._size
            stop = min(len(block), offset + len(column) - i, offset + 1024)
            # Index the view directly. An iterator exported from the view would
            # keep the OS mapping alive after a consumer stops mid-block.
            for j in range(offset, stop):
                if self._closed or store.closed or group._stopped or pool._closed:
                    self.check()
                if column._mapped is None and self._block is not block:
                    break  # interleaved random access moved this cursor
                yield block[j]
                i += 1

    def _release(self):
        self._start = self._block = None
        self._held.close()

    def index(self, run, values, endpoints):
        """Only identical source ranges and run boundaries can share a tree of local positions."""
        self.check()
        source = self._source
        size = run.tree_bytes(values)
        if endpoints:
            size += 2 * ((run.stop - run.start) // _BLOCK) * values._width
        key = source._identity, "extrema", self._span, run.start, run.stop, _BLOCK, endpoints

        def build():
            scratch = _Run(run.start, run.stop)
            ends = array(values._format, [0]) * (2 * ((run.stop - run.start) // _BLOCK)) if endpoints else None
            scratch._build(values, ends)
            return _Index(scratch.tree, ends)

        with ExitStack() as held:
            data = held.enter_context(source._cache._pool._acquire(
                key, size, build, lambda _: source._check(), level="derived", payload_type=_Index))
            self.check()
            run.release_index()
            self._indexes[run] = held.pop_all()
            run.lease = self
            run.tree, run.endpoints = data.tree, data.ends

    def release_index(self, run):
        self._indexes.pop(run).close()

    def close(self):
        self._closed = True
        for run in tuple(self._indexes):
            run.release_index()
        self._release()
