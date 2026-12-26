"""Cooperative byte accounting for work and decoded caches in one trust scope."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock, RLock
from weakref import WeakSet


_allocation = ContextVar("scientific_task_memory", default=None)


def _validate_size(size):
    if type(size) is not int or size < 0:
        raise ValueError("Expected a nonnegative byte reservation.")


class _TaskMemory:
    """Local subdivision of bytes already charged to the queue owner."""

    def __init__(self, budget, size):
        self.budget = budget
        self.limit = size
        self._available = size
        self.peak = 0
        self._lock = Lock()
        self._closed = False

    @property
    def available(self):
        with self._lock:
            return self._available

    @contextmanager
    def reserve(self, size):
        _validate_size(size)
        with self._lock:
            if self._closed:
                raise RuntimeError("Task memory reservation has ended.")
            if size > self._available:
                raise MemoryError("Working buffers exceed the task memory reservation.")
            self._available -= size
            self.peak = max(self.peak, self.limit - self._available)
        try:
            yield
        finally:
            with self._lock:
                self._available += size

    def close(self):
        with self._lock:
            self._closed = True


@contextmanager
def _task_memory(budget, size):
    # A worker receives the remaining byte count, never a cross-process lock.
    memory = None if size is None else _TaskMemory(budget, size)
    token = _allocation.set(memory)
    try:
        yield memory
    finally:
        _allocation.reset(token)
        if memory is not None:
            memory.close()


@contextmanager
def _hold_payload(budget, total):
    """Charge live payload bytes while preserving the ambient task for nested work."""
    task = _allocation.get()
    with ExitStack() as stack:
        # A separate store budget must not let a task exceed its own allowance.
        if task is not None and (budget is None or task.budget is not budget):
            stack.enter_context(task.reserve(total))
        if budget is not None:
            stack.enter_context(budget.reserve(total))
        yield


@contextmanager
def _read_workspace(budget, total, block_bytes):
    """Reserve a complete read before I/O, lending part of it to sequential block reads."""
    if not 0 <= block_bytes <= total:
        raise ValueError("Invalid nested block reservation.")
    with ExitStack() as stack:
        stack.enter_context(_hold_payload(budget, total))
        if budget is not None:
            stack.enter_context(_task_memory(budget, block_bytes))
        yield


@dataclass(frozen=True, slots=True)
class MemoryUsage:
    limit: int
    reserved: int
    cached: int

    @property
    def available(self):
        """Bytes admissible after eviction of disposable entries."""
        return self.limit - self.reserved


class MemoryBudget:
    """Reserve working bytes before I/O, evicting disposable decoded entries if needed."""

    def __init__(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative byte limit.")
        self._limit = limit
        self._reserved = 0
        self._lock = RLock()
        self._stores = WeakSet()

    def usage(self):
        with self._lock:
            return MemoryUsage(self._limit, self._reserved, sum(s._cached_size for s in self._stores))

    @property
    def limit(self):
        return self._limit

    def _attach(self, store):
        with self._lock:
            self._stores.add(store)

    def _cache_capacity(self, store):
        """Called under the shared lock after returning transient read buffers."""
        other = sum(s._cached_size for s in self._stores if s is not store)
        return min(store.cache_bytes, self._limit - self._reserved - other)

    def _try_acquire(self, size):
        """Charge the shared budget once. Contention has no eviction side effects."""
        _validate_size(size)
        with self._lock:
            available = self._limit - self._reserved
            if size > available:
                return False
            stores = tuple(self._stores)
            excess = sum(s._cached_size for s in stores) + size - available
            for store in stores:
                while excess > 0 and store._cache:
                    excess -= store._evict_oldest()
                if excess <= 0:
                    break
            self._reserved += size
            return True

    def _release(self, size):
        with self._lock:
            self._reserved -= size

    @contextmanager
    def reserve(self, size):
        """Use the current task's allowance on its budget, otherwise charge the host."""
        allocation = _allocation.get()
        if allocation is not None and allocation.budget is self:
            with allocation.reserve(size):
                yield
            return
        if not self._try_acquire(size):
            raise MemoryError("Working buffers exceed the shared memory budget.")
        try:
            yield
        finally:
            self._release(size)
