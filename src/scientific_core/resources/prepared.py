"""Single-flight, immutable byte representations in a host's trust scope."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Event, local
from time import perf_counter_ns

from .budget import ResourceBusy, Resources, _EMPTY
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..runtime.diagnostics import _counters
from ..transport.disk import _checkpoint


@dataclass(frozen=True, slots=True)
class PreparedKey:
    identity: str
    generation: str
    operation: str
    version: str
    parameters: str
    implementation: str
    reproducibility: str
    access: str

    def __post_init__(self):
        for value in (self.identity, self.generation, self.operation, self.version, self.parameters,
                      self.implementation, self.reproducibility, self.access):
            _check_identifier(value, "Prepared resource key")


@dataclass(frozen=True, slots=True)
class PreparedUsage:
    cached_bytes: int
    pinned_bytes: int
    preparing: int
    waiting: int
    hits: int
    misses: int
    evictions: int
    prefetched_bytes: int = 0
    used_prefetch_bytes: int = 0
    reused_bytes: int = 0
    shared_entries: int = 0
    estimated_prepare_ns: int = 0
    wait_ns: int = 0
    eviction_ns: int = 0
    bypasses: int = 0
    reused_input_bytes: int = 0

    @property
    def hit_rate(self):
        return self.hits / (self.hits + self.misses) if self.hits + self.misses else 0.0

    @property
    def prefetch_efficiency(self):
        return self.used_prefetch_bytes / self.prefetched_bytes if self.prefetched_bytes else 0.0


@dataclass(slots=True)
class _Entry:
    request: Resources
    readers: int = 1
    data: object | None = None
    waiting: int = 0
    retain: bool = True
    cost: int = 0
    ready: Event | None = None


_callbacks = local()


class PreparedCache:
    """Only idle entries participate in the existing MemoryBudget eviction list."""
    def __init__(self, group, max_bytes, authorize):
        if not callable(authorize):
            raise TypeError("Expected an authorization predicate.")
        self._group = group
        self._host = group._host
        self._condition = Condition(self._host._lock)
        self._authorize = authorize
        self._cache = OrderedDict()
        self._active = {}
        self._closed = False
        self._cached_size = self._pinned = self._waiting = 0
        self._hits = self._misses = self._evictions = 0
        self._prefetched = set()
        self._warmed = self._consumed = 0
        self._costs = {}
        self._reused = self._estimated = self._wait_ns = self._eviction_ns = self._bypasses = 0
        self._reused_input = 0
        self.resize(max_bytes)
        with self._condition:
            self._open()
            group._register_cache(self)

    def usage(self):
        with self._condition:
            return PreparedUsage(self._cached_size, self._pinned,
                                 sum(entry.data is None for entry in self._active.values()),
                                 self._waiting, self._hits, self._misses, self._evictions,
                                 self._warmed, self._consumed, self._reused,
                                 sum(e.readers > 1 for e in self._active.values()),
                                 self._estimated, self._wait_ns, self._eviction_ns, self._bypasses,
                                 self._reused_input)

    def _open(self):
        if self._closed or self._group._stopped:
            raise ScopeClosed("Prepared cache closed.")

    def _resident(self, key):
        """Admission hint only. The actual grant always checks permission and size."""
        with self._condition:
            return key in self._cache or key in self._active

    def ready(self, key, size):
        """Authorized cost hint. Never wait for a builder, pin data or count a hit."""
        if type(key) is not PreparedKey:
            raise TypeError("Expected an immutable PreparedKey.")
        if type(size) is not int or not 0 < size <= self._group.limits.memory_bytes:
            raise ValueError("Expected a positive size within the group limit.")
        if getattr(_callbacks, "busy", None):
            raise RuntimeError("Cannot inspect readiness from a cache callback.")
        with self._condition:
            self._open()
        _callbacks.busy = "check"
        try:
            self._check(key, self._authorize)
        finally:
            _callbacks.busy = None
        with self._condition:
            self._open()
            entry = self._active.get(key)
            data = entry.data if entry is not None else self._cache.get(key)
            return data is not None and len(data) == size

    def _remember_idle(self, key, payload):
        """Retain an already verified immutable value only in unused cache capacity."""
        with self._condition:
            if self._closed or self._group._stopped or self._group.pressure == "memory":
                return
            if key in self._cache or key in self._active or len(payload) > self._group._cache_capacity(self):
                return
            self._cache[key] = payload
            self._costs[key] = 0
            self._cached_size += len(payload)
            self._trim()

    def _evict_oldest(self):
        start = perf_counter_ns()
        key, data = self._cache.popitem(last=False)
        self._prefetched.discard(key)
        del self._costs[key]
        self._evictions += 1
        self._cached_size -= len(data)
        size = len(data)
        del data
        self._eviction_ns += perf_counter_ns() - start
        return size

    def _trim(self):
        capacity = self._group._cache_capacity(self)
        while self._cached_size > capacity and self._cache:
            self._evict_oldest()

    def resize(self, max_bytes):
        if type(max_bytes) is not int or not 0 <= max_bytes <= self._group.limits.memory_bytes:
            raise ValueError("Invalid prepared cache limit.")
        with self._condition:
            self._open()
            self.cache_bytes = max_bytes
            self._trim()

    def _check(self, key, authorize):
        _checkpoint()
        if authorize(key) is not True:
            raise PermissionError("Prepared resource unavailable.")
        _checkpoint()

    def _wait_for_entry(self, key, entry):
        # A short wait is cheaper than two shared ledger transactions. A longer
        # single-slot wait can lend the worker while another reader builds.
        if (self._condition.wait(.025) or entry.data is not None or self._closed
                or self._active.get(key) is not entry):
            return
        from ..runtime.context import _active
        ctx = _active.get()
        if ctx is None or ctx.slots != 1 or ctx._threads or not ctx._can_wait():
            return
        if entry.ready is None:
            entry.ready = Event()
        self._condition.release()
        try:
            try:
                # Periodically recheck access even when the producer never completes.
                ctx.wait_for(entry.ready, timeout=.25)
            except ResourceBusy as error:
                if error.resource != "waiting_tasks":
                    raise
        finally:
            self._condition.acquire()

    def _claim(self, key, size, authorize, retain):
        request = Resources(memory_bytes=size)
        while True:
            with self._condition:
                self._open()
            self._check(key, authorize)
            with self._condition:
                self._open()
                entry = self._active.get(key)
                if entry is not None:
                    if entry.request != request:
                        raise ValueError("Prepared resource size changed.")
                    if entry.data is None:
                        self._waiting += 1
                        entry.waiting += 1
                        start = perf_counter_ns()
                        try:
                            self._wait_for_entry(key, entry)
                        except BaseException:
                            if entry.data is not None:
                                self._drop(key, entry)
                            raise
                        finally:
                            self._wait_ns += perf_counter_ns() - start
                            entry.waiting -= 1
                            self._waiting -= 1
                        if entry.data is None:
                            continue
                        # The producer pinned a share before waking us. acquire()
                        # rechecks permission and cancellation before yielding it.
                    else:
                        entry.readers += 1
                else:
                    data = self._cache.get(key)
                    if data is not None and len(data) != size:
                        raise ValueError("Prepared resource size changed.")
                    # Promote the cached bytes to a reservation without charging twice.
                    if data is not None:
                        del self._cache[key]
                        self._cached_size -= size
                    try:
                        self._host._change(self._group, request)
                    except BaseException:
                        if data is not None:
                            self._cache[key] = data
                            self._cached_size += size
                        raise
                    entry = _Entry(request, data=data, retain=retain or data is not None,
                                   cost=self._costs.pop(key, 0))
                    self._active[key] = entry
                    self._pinned += size
                counters = _counters()
                if entry.data is None:
                    self._misses += 1
                    if counters is not None:
                        counters.prepared_misses += 1
                else:
                    entry.retain |= retain
                    self._hits += 1
                    if counters is not None:
                        counters.prepared_hits += 1
                return entry

    def _drop(self, key, entry):
        with self._condition:
            entry.readers -= 1
            if entry.readers:
                return
            del self._active[key]
            if entry.ready is not None:
                entry.ready.set()
            self._host._change(None, _EMPTY, source=self._group, previous=entry.request)
            self._pinned -= entry.request.memory_bytes
            if (not self._closed and entry.data is not None and entry.retain and len(entry.data) <= self.cache_bytes
                    and self._group.pressure != "memory"):
                self._cache[key] = entry.data
                self._costs[key] = entry.cost
                if key in self._prefetched:
                    self._cache.move_to_end(key, last=False)
                self._cached_size += len(entry.data)
                self._trim()
            else:
                self._bypasses += int(entry.data is not None)
                self._prefetched.discard(key)
            self._condition.notify_all()

    @contextmanager
    def acquire(self, key, size, prepare, *, prefetch=False):
        """Grant bytes until context exit. A failed builder never publishes."""
        if type(prefetch) is not bool:
            raise TypeError("Expected a boolean prefetch flag.")
        if type(key) is not PreparedKey or not callable(prepare):
            raise TypeError("Expected an immutable PreparedKey and a builder.")
        with self._acquire(key, size, prepare, self._authorize, prefetch=prefetch) as data:
            yield data

    @contextmanager
    def _acquire(self, key, size, prepare, authorize, *, prefetch=False, retain=True, level="public",
                 input_bytes=0, payload_type=bytes):
        """Only a derived builder can descend to a private, source-only input grant."""
        if type(size) is not int or not 0 < size <= self._group.limits.memory_bytes:
            raise ValueError("Expected a positive size within the group limit.")
        parent = getattr(_callbacks, "busy", None)
        if parent and (parent, level) != ("derived", "input"):
            raise RuntimeError("Cannot acquire prepared resources from a cache callback.")
        entry = None
        try:
            _callbacks.busy = "check"
            try:
                entry = self._claim(key, size, authorize, retain)
                if entry.data is None:
                    _callbacks.busy = level
                    start = perf_counter_ns()
                    data = prepare()
                    entry.cost = perf_counter_ns() - start
                    _callbacks.busy = "check"
                    if type(data) is not payload_type or len(data) != size:
                        raise ValueError("Prepared bytes do not match the declared size.")
                    self._check(key, authorize)
                    with self._condition:
                        self._open()
                        entry.data = data
                        if prefetch:
                            self._warmed += size
                            self._prefetched.add(key)
                        # A short producer can finish and release before any
                        # waiter resumes, even when idle retention is disabled.
                        entry.readers += entry.waiting
                        if entry.ready is not None:
                            entry.ready.set()
                        self._condition.notify_all()
                else:
                    self._check(key, authorize)
                    with self._condition:
                        self._open()
                        self._reused += size
                        self._reused_input += input_bytes
                        self._estimated += entry.cost
                        if not prefetch and key in self._prefetched:
                            self._prefetched.remove(key)
                            self._consumed += size
            finally:
                _callbacks.busy = parent
            yield entry.data
        finally:
            if entry is not None:
                self._drop(key, entry)

    def close(self):
        with self._condition:
            self._closed = True
            for entry in self._active.values():
                if entry.ready is not None:
                    entry.ready.set()
            self._cache.clear()
            self._costs.clear()
            self._prefetched.clear()
            self._cached_size = 0
            self._condition.notify_all()
