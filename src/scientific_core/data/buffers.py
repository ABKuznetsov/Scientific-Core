"""Bounded staging buffers. Completed bytes stay pinned by their last reader."""
from contextlib import contextmanager
from threading import RLock
from weakref import finalize

from ..lifecycle import ScopeClosed


class BufferSnapshot:
    """Share by reference. No public mutable alias or raw view escapes the pool."""
    __slots__ = ("_data", "_size", "__weakref__")

    def __init__(self, data, size, release):
        self._data, self._size = data, size
        finalize(self, release, data).atexit = False

    def __len__(self):
        return self._size

    def __bytes__(self):
        return bytes(memoryview(self._data)[:self._size])

    def readinto(self, destination, *, offset=0):
        """Copy at most the filled suffix into a caller-owned contiguous destination."""
        if type(offset) is not int or not 0 <= offset <= self._size:
            raise ValueError("Invalid buffer offset.")
        with memoryview(destination).cast("B") as target:
            if target.readonly:
                raise TypeError("Expected writable destination.")
            n = min(len(target), self._size - offset)
            target[:n] = memoryview(self._data)[offset:offset+n]
            return n

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("Transfer bytes, not a local buffer lease.")


class _Writer:
    def __init__(self, pool, data):
        self._pool, self._data, self._size = pool, data, 0

    def append(self, source):
        with memoryview(source).cast("B") as view, self._pool._lock:
            if self._data is None or self._pool._closed:
                raise ScopeClosed("Buffer writer closed.")
            end = self._size + len(view)
            if end > len(self._data):
                raise BufferError("Staging buffer is full.")
            self._data[self._size:end] = view
            self._size = end

    def _fill_ranges(self, source, ranges, checkpoint):
        """Gather ordered runs of a trusted typed view into an empty slot."""
        with self._pool._lock:
            if self._data is None or self._pool._closed:
                raise ScopeClosed("Buffer writer closed.")
            if self._size:
                raise BufferError("Expected an empty slot.")
            first = stop = end = 0
            with memoryview(self._data).cast(source.format) as target:
                for i, (a, b) in enumerate(ranges):
                    if not i % 64:
                        checkpoint()
                    if a == stop:
                        stop = b
                        continue
                    if stop > first:
                        next_end = end + (stop - first)
                        target[end:next_end] = source[first:stop]
                        end = next_end
                    first, stop = a, b
                if stop > first:
                    next_end = end + (stop - first)
                    target[end:next_end] = source[first:stop]
                    end = next_end
            self._size = end * source.itemsize

    def finish(self):
        with self._pool._lock:
            if self._data is None or self._pool._closed:
                raise ScopeClosed("Buffer writer closed.")
            snapshot = BufferSnapshot(self._data, self._size, self._pool._return)
            self._data = None
            return snapshot

    def __copy__(self):
        raise TypeError("Exclusive buffer writer.")

    def __reduce__(self):
        raise TypeError("Exclusive buffer writer.")


class _IdleBuffers:
    """Lease the complete frame set while any writer or snapshot is live."""

    def __init__(self, group, capacity, count):
        from ..resources import Resources
        self._group = group
        self._request = Resources(memory_bytes=capacity * count)
        if self._request.exceeds(group.limits):
            raise ValueError("Buffer set exceeds the resource group limit.")
        self._cache = []
        self._cached_size = 0
        group._register_cache(self)

    def _evict_oldest(self):
        size = self._cached_size
        self._cache.clear()
        self._cached_size = 0
        return size

    def close(self):
        self._evict_oldest()

    def acquire(self, capacity, count):
        host = self._group._host
        with host._lock:
            data, self._cache = self._cache, []
            self._cached_size = 0
            try:
                host._change(self._group, self._request)
            except BaseException:
                self._cache = data
                self._cached_size = len(data) * capacity
                raise
        try:
            return data or [bytearray(capacity) for _ in range(count)]
        except BaseException:
            self.release([])
            raise

    def release(self, data):
        from ..resources import Resources
        host = self._group._host
        with host._lock:
            host._change(None, Resources(), source=self._group, previous=self._request)
            if data and not self._group._stopped and self._group.pressure != "memory":
                self._cache = data
                self._cached_size = self._request.memory_bytes


class BufferPool:
    """A fixed number of private byte buffers, with nonblocking acquisition."""
    def __copy__(self):
        raise TypeError("Buffer pools have a single owner.")

    def __reduce__(self):
        raise TypeError("Buffer pools are local to the owner.")

    def __init__(self, capacity, *, count=2, resource_group=None, reclaim_idle=False):
        from ..resources import ResourceGroup, Resources
        if type(capacity) is not int or capacity < 1 or type(count) is not int or not 1 <= count <= 3:
            raise ValueError("Expected positive byte capacity and one to three buffers.")
        if resource_group is not None and type(resource_group) is not ResourceGroup:
            raise TypeError("Expected a resource group.")
        if type(reclaim_idle) is not bool or (reclaim_idle and resource_group is None):
            raise ValueError("Idle eviction requires a resource group.")
        self._lock = RLock()
        self._capacity, self._count = capacity, count
        self._idle = None
        self._closed = False
        self._busy = 0
        self._free = []
        self._pin = None
        self._owner = resource_group.child() if resource_group is not None else None
        try:
            if self._owner is not None:
                with self._owner._scope._guard():
                    if reclaim_idle:
                        self._idle = _IdleBuffers(self._owner, capacity, count)
                    else:
                        self._pin = self._owner.reserve(Resources(memory_bytes=capacity * count)).__enter__()
                    self._owner._scope.defer(self._stop)
            if not reclaim_idle:
                self._free = [bytearray(capacity) for _ in range(count)]
        except BaseException:
            self.close()
            raise

    @property
    def available(self):
        with self._lock:
            return 0 if self._closed else self._count - self._busy

    @contextmanager
    def writer(self):
        """The caller is the single writer for this slot until finish or context exit."""
        with self._lock:
            if self._closed:
                raise ScopeClosed("Buffer pool closed.")
            if self._idle is not None and not self._busy:
                self._free = self._idle.acquire(self._capacity, self._count)
            if not self._free:
                from ..resources import ResourceBusy
                raise ResourceBusy("frame_buffers")
            writer = _Writer(self, self._free.pop())
            self._busy += 1
        try:
            yield writer
        finally:
            with self._lock:
                data, writer._data = writer._data, None
            if data is not None:
                self._return(data)

    def _release_if_idle(self):
        if not self._busy and self._closed and self._pin is not None:
            pin, self._pin = self._pin, None
            return pin

    def _return(self, data):
        with self._lock:
            self._busy -= 1
            if not self._closed:
                self._free.append(data)
            if self._idle is not None and not self._busy:
                self._idle.release(self._free)
                self._free = []
            pin = self._release_if_idle()
        if pin is not None:
            pin.__exit__(None, None, None)

    def _stop(self):
        with self._lock:
            self._closed = True
            self._free.clear()
            pin = self._release_if_idle()
        if pin is not None:
            pin.__exit__(None, None, None)

    def close(self):
        self._stop()
        if self._owner is not None:
            self._owner.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
