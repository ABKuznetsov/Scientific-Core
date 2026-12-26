"""Local deterministic block graphs on immutable, absolute intervals of one numeric stream."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from graphlib import TopologicalSorter
from hashlib import sha256
from struct import Struct
from types import MappingProxyType

from ..lifecycle import ScopeClosed
from ..resources import ResourceBusy
from .fifo import _breaks
from .series import _check
from .reductions import ReductionBatch
from .shared import _buffers


@dataclass(frozen=True, slots=True)
class StreamStep:
    """One pure host operator returning a native q or d scalar per block."""
    name: str
    inputs: tuple[str, ...]
    compute: Callable
    format: str = "d"
    before: int = 0
    after: int = 0

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or not callable(self.compute)
                or type(self.inputs) is not tuple or not self.inputs
                or any(type(k) is not str or not k for k in self.inputs)
                or len(set(self.inputs)) != len(self.inputs)):
            raise ValueError("Expected a named operator and distinct input names.")
        if (type(self.format) is not str or self.format not in ("q", "d")
                or any(type(n) is not int or n < 0 for n in (self.before, self.after))):
            raise ValueError("Expected q or d and nonnegative block margins.")


@dataclass(frozen=True, slots=True)
class BlockInput:
    """A clipped original page or one computed scalar. Break positions are absolute."""
    first: int
    stop: int
    values: memoryview
    breaks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StepBlock:
    """Only declared dependencies, in chronological order, including available neighbours."""
    first: int
    stop: int
    inputs: MappingProxyType
    parameters: bytes


@dataclass(frozen=True, slots=True)
class ChainResult:
    """Detached target columns, ordered by absolute block ID, and per-step work counts."""
    first: int
    stop: int
    block_size: int
    outputs: MappingProxyType
    evaluated: MappingProxyType
    reused: MappingProxyType

    def interval(self, index):
        """Absolute half-open sample interval for a local output row."""
        base = self.first // self.block_size
        if type(index) is not int or not 0 <= index <= (self.stop-1)//self.block_size - base:
            raise IndexError(index)
        a = (base + index) * self.block_size
        return max(self.first, a), min(self.stop, a + self.block_size)


class StreamChain:
    """A private prepared cache per fixed graph and stream. Construct via ring.chain()."""

    def __init__(self, ring, steps, max_bytes, authorize, max_blocks):
        if (type(steps) is not tuple or not steps or any(type(s) is not StreamStep for s in steps)
                or type(max_blocks) is not int or max_blocks < 1):
            raise ValueError("Expected immutable stream steps and a positive block limit.")
        if authorize is not None and not callable(authorize):
            raise TypeError("Expected an access predicate.")
        self._ring = ring
        self._steps = {s.name:s for s in steps}
        self._channels = {name:i for i, name in enumerate(ring._names)}
        if len(steps) != len(self._steps) or self._steps.keys() & self._channels.keys():
            raise ValueError("Duplicate or ambiguous step name.")
        self._parents = {}
        for step in steps:
            if set(step.inputs) - self._channels.keys() - self._steps.keys():
                raise ValueError("Missing stream dependency.")
            self._parents[step.name] = tuple(k for k in step.inputs if k in self._steps)
        self._order = tuple(TopologicalSorter(self._parents).static_order())
        self._authorize = authorize
        self._limit = min(max_blocks, ring._pages)
        self._closed = False
        self._latest = None
        self._pool = ring._group.prepared_cache(max_bytes, authorize=self._allowed)

    @property
    def order(self):
        return self._order

    def _allowed(self, _key):
        if self._closed:
            raise ScopeClosed("Stream chain closed.")
        self._ring._open()
        return self._authorize is None or self._authorize() is True

    def _check(self, view):
        view._check()
        if not self._allowed(None):
            raise PermissionError("Stream chain access denied.")
        view._check()
        self._pool._open()

    def _checkpoint(self):
        _check()
        self._ring._open()
        self._pool._open()

    def usage(self):
        """Cache hits, misses, pinned and idle payload bytes."""
        return self._pool.usage()

    def close(self):
        with self._ring._lock:
            self._closed = True
            self._latest = None
            self._ring._chains.discard(self)
            self._pool.close()

    def working_bytes(self, blocks=None):
        """Conservative task payload grant, excluding host operator scratch and cache pins."""
        if blocks is None:
            blocks = self._limit
        if type(blocks) is not int or not 1 <= blocks <= self._limit:
            raise ValueError("Invalid working set size.")
        scratch = max(min(blocks, 1+s.before+s.after) *
                      sum(self._ring._stride if k in self._channels else 8 for k in s.inputs)
                      for s in self._steps.values())
        return 16*blocks*len(self._steps) + scratch

    def _plan(self, targets):
        if targets is None:
            return self.order, self.order
        if (type(targets) is not tuple or not targets
                or any(type(k) is not str or k not in self._steps for k in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("Expected distinct target step names.")
        needed = set(targets)
        for k in reversed(self.order):
            if k in needed:
                needed.update(self._parents[k])
        return tuple(k for k in self.order if k in needed), targets

    def run(self, first=None, stop=None, *, targets=None, parameters=None, overrides=None,
            snapshot=None):
        """Pin one generation. Parameters are bytes per step, overrides keyed by (step, block ID)."""
        order, targets = self._plan(targets)
        parameters = {} if parameters is None else dict(parameters)
        overrides = {} if overrides is None else dict(overrides)
        if any(type(k) is not str or k not in self._steps or type(v) is not bytes
               for k,v in parameters.items()):
            raise ValueError("Invalid stream parameter.")
        self._ring._group._host._pace_stream(self._checkpoint)
        with self._ring.acquire(snapshot=snapshot) as view:
            self._check(view)
            first = view.first if first is None else first
            stop = view.stop if stop is None else stop
            if (type(first) is not int or type(stop) is not int
                    or not view.first <= first < stop <= view.stop):
                raise IndexError("Requested range is outside the live stream.")
            size = self._ring._size
            base, last = first//size, (stop-1)//size
            n = last-base+1
            if n > self._limit:
                raise MemoryError("Too many blocks in one stream request.")
            for key, value in overrides.items():
                if (type(key) is not tuple or len(key) != 2 or type(key[0]) is not str
                        or key[0] not in self._steps or type(key[1]) is not int
                        or not base <= key[1] <= last or type(value) is not bytes):
                    raise ValueError("Expected an in-range (step, absolute block ID) override.")
            with _buffers(self._ring._group, self.working_bytes(n)):
                result = self._evaluate(view, first, stop, base, n, order, targets,
                                        parameters, overrides)
            self._check(view)
            return result

    def _evaluate(self, view, first, stop, base, n, order, targets, parameters, overrides):
        # The cache owns the complete packed graph, including intermediates. Keep only
        # fingerprints and coordinates here so UARM eviction really releases the data.
        settings = {k: (sha256(parameters.get(k, b"")).digest(), {}) for k in order}
        for (name, page), data in overrides.items():
            if name in settings:
                settings[name][1][page] = sha256(data).digest()
        # Bound each idle cache key even when the host supplies many overrides.
        signature = sha256()
        for default, edits in settings.values():
            signature.update(default)
            signature.update(len(edits).to_bytes(8, "big"))
            for page, digest in sorted(edits.items()):
                signature.update(page.to_bytes(8, "big"))
                signature.update(digest)
        key = (first, stop, order, signature.digest())
        counts = dict.fromkeys(order, 0)
        size = n*8*len(order)

        def finish(data):
            outputs = {}
            for k in targets:
                start = order.index(k)*n*8
                outputs[k] = ReductionBatch(data[start:start+n*8], self._steps[k].format, n, n, counts[k])
            return ChainResult(first, stop, self._ring._size, MappingProxyType(outputs),
                               MappingProxyType(counts), MappingProxyType({k:n-v for k,v in counts.items()}))

        def missing():
            # The cache may have been trimmed between the hint and the actual claim.
            raise _Evicted

        previous = self._latest
        with ExitStack() as held:
            baseline = None
            if (previous is not None and previous.key != key
                    and previous.first < stop and first < previous.stop
                    and not self._pool._resident(key) and self._pool._resident(previous.key)):
                try:
                    baseline = held.enter_context(self._pool._acquire(
                        previous.key, previous.size, missing, self._allowed))
                except (_Evicted, ResourceBusy):
                    pass

            def prepare():
                return self._compute(view, first, stop, base, n, order, parameters, overrides,
                                     settings, previous, baseline, counts)

            if size > self._pool.cache_bytes:
                return finish(prepare())
            with self._pool._acquire(key, size, prepare, self._allowed, level="derived") as data:
                # Return the old grant first. The new generation must remain the
                # most recent entry even when the cache fits just one result.
                baseline = None
                held.close()
                result = finish(data)
                self._check(view)
                with self._ring._lock:
                    self._pool._open()
                    # A slower computation can finish after a more recent stream
                    # generation. Keep the freshest baseline for the next update.
                    if self._latest is None or view.stop >= self._latest.source_stop:
                        self._latest = _Generation(key, first, stop, order, settings, size, view.stop)
                return result

    def _compute(self, view, first, stop, base, n, order, parameters, overrides,
                 settings, previous, baseline, counts):
        ring, size = view._ring, view._ring._size
        staged, changes = {}, {}
        old = {}
        if baseline is not None:
            old_base = previous.first//size
            stride = previous.size//len(previous.order)
            old = {name:memoryview(baseline)[i*stride:(i+1)*stride]
                   for i,name in enumerate(previous.order)}
            # Only copy blocks with identical absolute sample bounds. A clipped
            # first/last page requires fresh data even when its ID did not change.
            left = 0 if previous.first == first else (max(first,previous.first)+size-1)//size-base
            right = n if previous.stop == stop else min(stop,previous.stop)//size-base
            if left >= right:
                old.clear()

        def bounds(i):
            a = (base+i)*size
            return max(first, a), min(stop, a+size)

        def inputs(step, lo, hi):
            data = {k:[] for k in step.inputs}
            raw_names = tuple(k for k in step.inputs if k in self._channels)
            width = ring._stride//size
            for j in range(lo, hi):
                a, b = bounds(j)
                if raw_names:
                    with view._lock:
                        view._check()
                        page = ring._page(base+j)
                    origin = (base+j)*size
                    breaks = _breaks(page, ring._mask, origin, a, b)
                    for k in raw_names:
                        offset = self._channels[k]*ring._stride
                        raw = page[offset+(a-origin)*width:offset+(b-origin)*width]
                        data[k].append(BlockInput(a, b, memoryview(raw).cast(ring._fmt), breaks))
                for k in self._parents[step.name]:
                    raw = bytes(staged[k][8*j:8*j+8])
                    data[k].append(BlockInput(a, b, memoryview(raw).cast(self._steps[k].format), ()))
            return MappingProxyType({k:tuple(v) for k,v in data.items()})

        for name in order:
            self._check(view)
            step = self._steps[name]
            staged[name] = output = bytearray(n*8)
            pack = Struct("=" + step.format).pack
            default = parameters.get(name, b"")
            dirty = range(n)
            if name in old:
                offset = base+left-old_base
                output[left*8:right*8] = old[name][8*offset:8*(offset+right-left)]
                prior, edits = previous.settings[name]
                current, updated = settings[name]
                if prior == current:
                    # An input at j affects output rows j-after ... j+before.
                    start = 0 if first == previous.first else min(n, left+step.before)
                    end = n if stop == previous.stop else max(0, right-step.after)
                    dirty = set(range(start)) | set(range(end,n))
                    for page in edits.keys() | updated.keys():
                        if (base <= page < base+n and
                                edits.get(page,prior) != updated.get(page,current)):
                            dirty.add(page-base)
                    for parent in self._parents[name]:
                        # Merge overlapping dependency ranges before visiting rows.
                        end = 0
                        for j in changes[parent]:
                            new_end = min(n,j+step.before+1)
                            dirty.update(range(max(end,j-step.after), new_end))
                            end = new_end
                    dirty = sorted(dirty)

            changes[name] = []
            for i in dirty:
                self._check(view)
                a, b = bounds(i)
                lo, hi = max(0,i-step.before), min(n,i+step.after+1)
                params = overrides.get((name, base+i), default)
                block = StepBlock(a, b, inputs(step,lo,hi), params)
                value = step.compute(block)
                del block
                if type(value) not in ((int,) if step.format == "q" else (int, float)):
                    raise TypeError("Operator must return a scalar matching its declared format.")
                counts[name] += 1
                raw = pack(value)
                # Compare the native bits, including signed zeros and NaN payloads.
                if name not in old or not left <= i < right or output[8*i:8*i+8] != raw:
                    changes[name].append(i)
                    output[8*i:8*i+8] = raw
        self._check(view)
        return b"".join(staged.values())


@dataclass(frozen=True, slots=True)
class _Generation:
    key: tuple
    first: int
    stop: int
    order: tuple
    settings: dict
    size: int
    source_stop: int


class _Evicted(Exception):
    pass
