"""Bounded, owner-published numeric streams. No files or writable views escape a reader."""
from array import array
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from operator import index
from sys import maxsize
from tempfile import TemporaryFile
from threading import RLock
from types import MappingProxyType

from ..lifecycle import ScopeClosed
from ..resources import Resources, ResourceBusy
from ..transport.memory import _allocation
from .series import SeriesCurve, TimeSeries, UniformAxis, _check, _curve
from .shared import _buffers
from .streams import StreamConflict, StreamGap


@dataclass(frozen=True, slots=True)
class StreamStats:
    first: int
    stop: int
    readers: int
    archived: int
    batches: int
    blocked: int
    updated_pages: int
    updated_parents: int
    page_reads: int
    reservation: Resources
    generations: int = 0
    retained_pages: int = 0
    archive_backlog: int = 0
    archive_busy: bool = False


@dataclass(frozen=True, slots=True)
class SampleBatch:
    """Detached native channel bytes and absolute break positions for a host archive."""
    first: int
    stop: int
    times: UniformAxis
    format: str
    channels: MappingProxyType
    breaks: tuple
    _receipt: tuple = field(repr=False, compare=False)


def _breaks(raw, mask, base, first, stop):
    flags = int.from_bytes(raw[-mask:], "little")
    positions = []
    while flags:
        at = base + (flags & -flags).bit_length() - 1
        if first <= at < stop:
            positions.append(at)
        flags &= flags-1
    return tuple(positions)


def _merge(a, b):
    # Equal extrema always choose the earliest absolute sample, including across wrap.
    if a[1] < 0:
        return (*b[:4], a[4] | b[4])
    if b[1] < 0:
        return (*a[:4], a[4] | b[4])
    lo = a if (a[0], a[1]) <= (b[0], b[1]) else b
    hi = a if (a[2], -a[3]) >= (b[2], -b[3]) else b
    return lo[0], lo[1], hi[2], hi[3], a[4] | b[4]


def _summary(values, start, split, floating):
    # A leaf with a gap is never used whole in a continuous-run reduction.
    if floating and not all(map(isfinite, values)):
        return 0, -1, 0, -1, 1
    low, high = min(values), max(values)
    return low, start + values.index(low), high, start + values.index(high), int(split)


class _Tree:
    def __init__(self, base, pages, fmt, slots, stride, pairs):
        self.base = base
        self.values = array(fmt, [0]) * (4*base)
        self.ids = array("q", [-1]) * (4*base)
        self.split = bytearray(2*base)
        self.ends = array(fmt, [0]) * (2*pages)
        self.stride = stride
        self.pairs = pairs
        self.offsets = bytearray(2*pairs*slots)

    def stage(self, slot, values, start, split, floating):
        """Store offsets against a spare physical slot, never a live logical page."""
        stride = self.stride
        if not stride or split:
            return _summary(values, start, split, floating)
        best = (0, -1, 0, -1, 0)
        cursor = 2*slot*self.pairs
        for i in range(0, len(values), stride):
            if not i % (256*stride):
                _check()
            part = _summary(values[i:i+stride], start+i, False, floating)
            if part[4]:
                return part  # Nonfinite page. Its offsets must never be consulted.
            if i+stride <= len(values):
                self.offsets[cursor] = part[1]-start-i
                self.offsets[cursor+1] = part[3]-start-i
                cursor += 2
            best = _merge(best, part)
        return best

    def get(self, k):
        a = k*2
        return self.values[a], self.ids[a], self.values[a+1], self.ids[a+1], self.split[k]

    def end(self, i):
        return self.ends[i]

    def aligned(self, start, end, nodes):
        # Nodes may be in either physical order. Break ties by absolute ID.
        values, ids = self.values, self.ids
        i = nodes[0]
        j = i+1
        minimum, maximum = values[i], values[j]
        for node in nodes[1:]:
            a,b = values[node], values[node+1]
            if a < minimum or a == minimum and ids[node] < ids[i]:
                i,minimum = node,a
            if b > maximum or b == maximum and ids[node+1] < ids[j]:
                j,maximum = node+1,b
        return minimum, ids[i], maximum, ids[j], self.ends[start], self.ends[end]

    def prepare(self, leaves):
        # Build a private overlay. Deduplicate shared ancestors once per level.
        changes = {self.base+p: value for p, value in leaves.items()}
        layer = set(changes)
        while 1 not in layer:
            _check()
            layer = {k//2 for k in layer}
            for k in layer:
                left = changes.get(2*k) or self.get(2*k)
                right = changes.get(2*k+1) or self.get(2*k+1)
                changes[k] = _merge(left, right)
        return changes

    def apply(self, changes):
        for k, item in changes.items():
            a = k*2
            self.values[a], self.ids[a], self.values[a+1], self.ids[a+1], self.split[k] = item

    def special(self, left, right, positive):
        """Find only leaves needing a sample-level split, skipping regular subtrees."""
        def visit(k, a, b):
            if a >= right or b <= left:
                return
            node = self.get(k)
            if not node[4] and (not positive or node[0] > 0):
                return
            if k >= self.base:
                yield a
            else:
                mid = (a+b)//2
                yield from visit(2*k, a, mid)
                yield from visit(2*k+1, mid, b)
        yield from visit(1, 0, self.base)


class StreamingBuffer:
    """One local writer and bounded read leases over a uniform multichannel FIFO."""

    def __init__(self, group, channels, capacity, *, format="f", block_size=1024, max_batch=None,
                 start=0, step=1, storage="memory", require_archive=False, detail_stride=0,
                 retained_pages=0, max_generations=4):
        if (type(channels) is not tuple or not channels or any(type(n) is not str or not n for n in channels)
                or len(set(channels)) != len(channels)):
            raise ValueError("Expected distinct nonempty channel names.")
        if (type(capacity) is not int or not 1 <= capacity <= maxsize
                or type(block_size) is not int or not 1 <= block_size <= 1024**2
                or type(format) is not str or format not in ("f", "d", "i", "q")
                or storage not in ("memory", "disk") or type(require_archive) is not bool):
            raise ValueError("Invalid FIFO dimensions, layout or policy.")
        if max_batch is None:
            max_batch = min(capacity, 65536)
        if type(max_batch) is not int or not 1 <= max_batch <= capacity:
            raise ValueError("Batch bound must fit the ring.")
        if (type(retained_pages) is not int or retained_pages < 0
                or type(max_generations) is not int or max_generations < 1):
            raise ValueError("Expected a nonnegative retention limit and a positive generation limit.")
        self._clock = UniformAxis(capacity, start, step)
        self._group = group
        self._capacity, self._batch = capacity, max_batch
        self._names, self._fmt = channels, format
        self._size = size = min(block_size, capacity)
        if type(detail_stride) is not int or (detail_stride and not 2 <= detail_stride <= 256):
            raise ValueError("Expected detail_stride=0 or a subpage width from 2 to 256.")
        pairs = size//detail_stride if detail_stride else 0
        self._pages = pages = (capacity+size-1)//size+1
        self._stride = stride = size*array(format).itemsize
        self._mask = (size+7)//8
        self._length = length = stride*len(channels) + self._mask
        base = 1 << (pages-1).bit_length()
        spare = (max_batch+size-2)//size+1
        slots = pages + spare + retained_pages
        if slots >= 2**32 or length*slots > maxsize:
            raise ValueError("FIFO exceeds local address limits.")
        width = array(format).itemsize
        trees = len(channels)*(4*base*(width+8) + 2*base + 2*pages*width + 2*pairs*slots)
        # Native arrays, page routing, SHA-256, staging, current input and one hot page.
        ram = trees + 4*pages + 32*slots + (spare+4)*length
        if retained_pages:
            # One path per retained page and one root per pinned stop. A late
            # reader can need a different set of pages after other readers exit.
            paths = retained_pages + min(spare, retained_pages)
            nodes = paths*(base.bit_length()-1) + max_generations
            ram += len(channels)*(nodes*(2*width+17) + paths*2*width)
            ram += 4*retained_pages
        if storage == "memory":
            self._request = Resources(memory_bytes=ram + slots*length)
        else:
            self._request = Resources(memory_bytes=ram, disk_bytes=slots*length, files=1)
        self._lock = RLock()
        self._writer = RLock()
        self._io = RLock()
        self._token = object()
        self._chains = set()
        self._closed = self._busy = False
        self._archive = require_archive
        self._archiving = False
        self._archive_end = None
        self._history = None
        self._scheduler = None
        self._floor = self._stop = self._archived = self._batches = self._readers = self._blocked = 0
        self._leaves = self._parents = self._reads = 0
        self._hot = self._file = None
        with ExitStack() as held:
            held.enter_context(group.reserve(self._request))
            self._slots = array("I", range(pages))
            self._spares = list(range(pages, pages+spare))
            if retained_pages:
                from .live import _History
                self._history = _History(self, pages+spare, retained_pages, max_generations)
            self._trees = [_Tree(base, pages, format, slots, detail_stride, pairs) for _ in channels]
            self._entries = [None]*slots
            if storage == "disk":
                self._file = held.enter_context(TemporaryFile(dir=group._host.disk.directory, buffering=0))
                self._file.truncate(slots*length)
            self._lifetime = held.pop_all()

    def usage(self):
        with self._lock:
            history = self._history
            return StreamStats(max(self._floor, self._stop-self._capacity), self._stop, self._readers,
                               self._archived, self._batches, self._blocked, self._leaves,
                               self._parents, self._reads, Resources() if self._closed else self._request,
                               len(history.versions) if history else 0,
                               history.capacity-len(history.free) if history else 0,
                               self._stop-self._archived if self._archive else 0, self._archiving)

    def _open(self):
        if self._closed or self._group._stopped:
            raise ScopeClosed("Streaming buffer closed.")

    def _page(self, page):
        return self._read_slot(self._slot(page % self._pages))

    def _slot(self, p):
        return self._slots[p]

    def _read_slot(self, slot, expected=None):
        with self._io:
            self._open()
            if expected is not None and self._entries[slot] is not expected:
                return None  # The archive observed a slot recycled before its read.
            if self._file is None:
                return self._entries[slot]
            if self._hot is not None and self._hot[0] == slot:
                return self._hot[1]
            self._file.seek(slot*self._length)
            raw = self._file.read(self._length)
            if len(raw) != self._length or sha256(raw).digest() != self._entries[slot]:
                raise ValueError("Corrupt FIFO page.")
            self._reads += 1
            self._hot = slot, raw
            return raw

    def _archive_page(self, page):
        # The protected interval cannot expire, but an incomplete physical
        # page can move while we wait for the file cursor. Re-resolve on reuse.
        while True:
            _check()
            with self._lock:
                self._open()
                slot = self._slot(page % self._pages)
                expected = self._entries[slot]
                if self._file is None:
                    return expected
            raw = self._read_slot(slot, expected)
            if raw is not None:
                return raw

    def _stage(self, slot, raw):
        if self._file is None:
            self._entries[slot] = raw
        else:
            digest = sha256(raw).digest()
            with self._io:
                if self._hot is not None and self._hot[0] == slot:
                    self._hot = None
                self._entries[slot] = None
                self._file.seek(slot*self._length)
                if self._file.write(raw) != self._length:
                    raise OSError("Short FIFO page write.")
                self._entries[slot] = digest

    def _deny(self, reason):
        with self._lock:
            self._blocked += 1
        raise ResourceBusy(reason)

    def append(self, channels, *, first=None, breaks=()):
        """Publish one aligned packet. Breaks are offsets of the first samples after gaps."""
        return self._write(None, channels, first, breaks)

    def _write(self, owner, channels, first, breaks):
        if not self._writer.acquire(blocking=False):
            self._deny("writer")
        try:
            with self._lock:
                self._open()
                if self._scheduler is not owner:
                    self._deny("scheduler")
                if self._busy:
                    self._deny("writer")
                if self._readers and self._history is None:
                    self._deny("readers")
                self._position(first, self._stop)
                self._busy = True
            try:
                return self._append(channels, breaks)
            finally:
                with self._lock:
                    self._busy = False
        finally:
            self._writer.release()

    @staticmethod
    def _position(first, expected):
        if first is not None:
            if type(first) is not int or first < 0:
                raise ValueError("Expected a nonnegative absolute position.")
            if first < expected:
                raise StreamConflict("Position has already been published.")
            if first > expected:
                raise StreamGap(expected, first)

    def _packet(self, channels, first, breaks):
        if type(channels) is not dict or set(channels) != set(self._names):
            raise ValueError("Supply all channels in the same packet.")
        inputs = []
        n = None
        for name in self._names:
            data = channels[name]
            if type(data) not in (array, bytes, memoryview):
                raise TypeError("Expected native typed arrays, bytes or contiguous views.")
            with memoryview(data) as view:
                if not view.c_contiguous or view.ndim != 1 or view.format not in ("B", self._fmt):
                    raise ValueError("Input must match the declared native format.")
                width = self._stride//self._size
                count, tail = divmod(view.nbytes, width)
                if tail or not 1 <= count <= self._batch or n is not None and count != n:
                    raise ValueError("Invalid packet size or channel alignment.")
                n = count
                inputs.append(data if type(data) is bytes else bytes(view))
        if type(breaks) is not tuple or any(type(i) is not int or not 0 <= i < n for i in breaks):
            raise ValueError("Invalid gap offset.")
        end = first + n
        if end > 2**63-1:
            raise OverflowError("Absolute sample ID exhausted.")
        UniformAxis(end, self._clock.start, self._clock.step)
        return inputs, end

    def _append(self, channels, breaks):
        _check()
        inputs, end = self._packet(channels, self._stop, breaks)
        width = self._stride//self._size
        size = self._size
        pages = range(self._stop//size, (end-1)//size + 1)
        with self._lock:
            if self._archive and end-self._capacity > self._archived:
                self._deny("archive")
            if self._history:
                self._history.needed(page % self._pages for page in pages)
        marks = {}
        for i in breaks:
            page, pos = divmod(self._stop+i, size)
            marks[page] = marks.get(page, 0) | 1 << pos
        pending = []
        leaves = [{} for _ in inputs]
        for page in pages:
            _check()
            p = page % self._pages
            base = page*size
            lo, hi = max(0, self._stop-base), min(size, end-base)
            # A recovered window or the first packet after a recorded loss
            # can start inside a page. Its inaccessible prefix has no samples.
            clipped = lo and self._stop == self._floor
            target = bytearray(self._page(page)) if lo and not clipped else bytearray(self._length)
            mask = marks.get(page, 0)
            if lo and not clipped:
                mask |= int.from_bytes(target[-self._mask:], "little")
            target[-self._mask:] = mask.to_bytes(self._mask, "little")
            endpoints = []
            slot = self._spares[len(pending)]
            offset = (base+lo-self._stop)*width
            for j, data in enumerate(inputs):
                dest = j*self._stride
                target[dest+lo*width:dest+hi*width] = data[offset:offset+(hi-lo)*width]
                values = tuple(memoryview(target)[dest:dest+hi*width].cast(self._fmt))
                leaves[j][p] = self._trees[j].stage(slot, values, base, bool(mask) or base < self._floor,
                                                   self._fmt in ("d","f"))
                endpoints.append((values[0], values[-1]))
            self._stage(slot, bytes(target))
            pending.append((p, slot, endpoints))
        updates = [t.prepare(layer) for t, layer in zip(self._trees, leaves)]
        history = self._history
        slots, nodes = {}, {}
        while True:
            _check()
            with self._lock:
                self._open()
                if history is None:
                    return self._publish(end, pending, updates, {})
                changes = history.needed(leaves[0])
                missing = changes.keys() - slots.keys()
                if not missing:
                    replacements = history.retain(changes, slots, nodes)
                    return self._publish(end, pending, updates, replacements)
            # While staging, only the current stop can gain a new generation.
            # A second pass covers it even if the original readers have left.
            history.prepare(missing, slots, nodes)

    def _publish(self, end, pending, updates, replacements):
        # No callbacks, disk operations or cancellation points during publication.
        for i, (p, slot, ends) in enumerate(pending):
            self._spares[i], self._slots[p] = replacements.get(p, self._slots[p]), slot
            for t, (a,b) in zip(self._trees, ends):
                t.ends[2*p], t.ends[2*p+1] = a,b
        for tree, changes in zip(self._trees, updates):
            tree.apply(changes)
        self._stop = end
        self._batches += 1
        self._leaves = len(pending)
        self._parents = len(updates[0])-self._leaves
        return end

    @contextmanager
    def acquire(self, *, snapshot=None):
        """Pin the current generation. Each consumer owns one independent read cursor."""
        with self._lock:
            self._open()
            history = self._history
            if self._busy and history is None:
                self._deny("writer")
            if self._stop == self._floor:
                raise LookupError("No samples have been published.")
            if snapshot is not None:
                if type(snapshot) is not StreamSnapshot or snapshot._ring._token is not self._token:
                    raise ValueError("Expected a lease from this stream.")
                if snapshot._closed:
                    raise ScopeClosed("Stream lease expired.")
                source = snapshot._ring
                if history:
                    source.readers += 1
            else:
                source = history.pin() if history else self
            self._readers += 1
        try:
            snapshot = StreamSnapshot(source, self._token)
            try:
                yield snapshot
            finally:
                snapshot.close()
        finally:
            with self._lock:
                self._readers -= 1
                if history:
                    history.release(source)

    def window(self, start, end, **options):
        with self.acquire() as snapshot:
            return snapshot.series.window(start, end, **options)

    def chain(self, steps, *, max_bytes, authorize=None, max_blocks=65536):
        """Bind a fixed block graph to this stream and its shared UARM budget."""
        from .chains import StreamChain
        with self._group._scope._guard(), self._lock:
            self._open()
            chain = StreamChain(self, steps, max_bytes, authorize, max_blocks)
            self._chains.add(chain)
            return chain

    def scheduler(self, commit, *, pending_packets=2, archive_samples=None,
                  archive_request=Resources(1), high_water=.75, low_water=.25, frame_ms=1000/60):
        """Bind one owner-polled UARM scheduler for acquisition, archive, plots and computation."""
        from .scheduling import StreamScheduler
        with self._group._scope._guard(), self._lock:
            self._open()
            if self._scheduler or self._busy or self._archiving:
                self._deny("scheduler")
            self._scheduler = StreamScheduler(self, self._token, commit, pending_packets,
                                              archive_samples, archive_request, high_water, low_water,
                                              frame_ms)
            return self._scheduler

    def acknowledge(self, batch):
        """The host confirms durable archiving of a contiguous prefix after its own commit."""
        with self._lock:
            self._open()
            if self._scheduler:
                self._deny("scheduler")
            if self._archiving:
                self._deny("archive_writer")
            if (not self._archive or type(batch) is not SampleBatch
                    or batch._receipt != (self._token,batch.first,batch.stop)
                    or batch.first != self._archived or not batch.first < batch.stop <= self._stop):
                raise StreamConflict("Expected the next archive packet from this buffer.")
            self._archived = batch.stop
            self._archive_end = None

    def _archive_limit(self, max_samples):
        limit = self._batch if max_samples is None else max_samples
        if type(limit) is not int or not 1 <= limit <= self._batch:
            raise ValueError("Expected a positive limit within max_batch.")
        return limit

    def archive_working_bytes(self, max_samples=None):
        """Task payload for one archive job, excluding host commit scratch."""
        return 2*self._archive_limit(max_samples)*(self._stride//self._size)*len(self._names)

    def archive_next(self, commit, *, max_samples=None):
        """Commit one contiguous batch. Return its exclusive stop or None if caught up."""
        return self.archive_pending(commit, max_samples=max_samples, max_batches=1)

    def archive_pending(self, commit, *, max_samples=None, max_batches=None):
        """Drain at most the prefix visible at entry. Retry the first unconfirmed range."""
        return self._drain(None, commit, max_samples, max_batches)

    def _drain(self, owner, commit, max_samples, max_batches, *, local_prefix=None):
        if not callable(commit):
            raise TypeError("Expected an archive commit callback.")
        limit = self._archive_limit(max_samples)
        if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
            raise ValueError("Expected a positive batch limit.")
        with self._lock:
            self._open()
            if self._scheduler is not owner:
                self._deny("scheduler")
            if not self._archive:
                raise ValueError("Enable require_archive for ordered delivery.")
            if self._archiving:
                self._deny("archive_writer")
            first, target = self._archived, self._stop
            if first == target:
                return None
            if self._archive_end is not None and self._archive_end-first > limit:
                raise ValueError("Retry must allow the entire pending batch.")
            self._archiving = True
        try:
            if local_prefix is not None:
                # Only a local journal can collapse acknowledgements. Verify
                # each bounded slice with the usual page and memory checks.
                # A failed slice leaves the whole FIFO prefix protected.
                stop, confirm = local_prefix
                if (owner is None or self._archive_end is not None or
                        not first < stop <= min(target, first+4*limit)):
                    raise StreamConflict("Invalid local archive interval.")
                batches = 0
                for pos in range(first, stop, limit):
                    _check()
                    end = min(pos+limit, stop)
                    with _buffers(self._group, self.archive_working_bytes(end-pos)):
                        _detach(self, pos, end, self._archive_page, self._open)
                    batches += 1
                _check()
                confirm(first, stop, batches)
                with self._lock:
                    self._archived = stop
                return stop
            count = 0
            while first < target and (max_batches is None or count < max_batches):
                _check()
                with self._lock:
                    self._open()
                    stop = self._archive_end or min(first+limit, target)
                # The archive frontier already protects the samples from eviction.
                # A full set of display generations leaves this path open.
                with _buffers(self._group, self.archive_working_bytes(stop-first)):
                    batch = _detach(self, first, stop, self._archive_page, self._open)
                    _check()
                    with self._lock:
                        self._open()
                        self._archive_end = stop
                    if commit(batch) is not True:
                        raise OSError("Archive commit was not confirmed.")
                    del batch
                    # Once the host has committed, advance before checking cancellation.
                    with self._lock:
                        self._open()
                        self._archived = first = stop
                        self._archive_end = None
                count += 1
            return first
        finally:
            with self._lock:
                self._archiving = False

    def close(self):
        with self._writer, self._lock, self._io:
            if self._closed:
                return
            if self._scheduler:
                raise ResourceBusy("scheduler")
            if self._busy:
                raise ResourceBusy("writer")
            self._closed = True
            if self._history:
                self._history.clear()
                self._history = None
            for chain in tuple(self._chains):
                chain.close()
            self._hot = self._file = None
            self._entries.clear()
            self._trees.clear()
            self._slots = self._spares = None
            self._lifetime.close()


def _detach(r, first, stop, read_page, check):
    width = r._stride//r._size
    result = [bytearray() for _ in r._names]
    breaks = []
    for page in range(first//r._size, (stop-1)//r._size+1):
        raw = read_page(page)
        base = page*r._size
        a, b = max(0, first-base), min(r._size, stop-base)
        for j, target in enumerate(result):
            p = j*r._stride
            target.extend(memoryview(raw)[p+a*width:p+b*width])
        breaks.extend(_breaks(raw, r._mask, base, first, stop))
    data = MappingProxyType({k:bytes(v) for k,v in zip(r._names, result)})
    check()
    axis = UniformAxis(stop-first, r._clock.start, r._clock.step, offset=first)
    return SampleBatch(first, stop, axis, r._fmt, data, tuple(breaks),
                       (r._token,first,stop))


class StreamSnapshot:
    """One reader. Local curve positions translate to absolute IDs by adding first."""

    def __init__(self, ring, token):
        if token is not ring._token:
            raise TypeError("Use StreamingBuffer.acquire() to pin samples.")
        self._ring = ring
        self._lock = ring._lock if isinstance(ring, StreamingBuffer) else RLock()
        self._closed = False
        self._first = max(ring._floor, ring._stop-ring._capacity)
        self._stop = ring._stop
        times = self._axis(self._first, self._stop)
        rows = {name: _Row(self, j) for j, name in enumerate(ring._names)}
        self._series = TimeSeries._from_stream(self, times, rows)

    @property
    def first(self):
        return self._first

    @property
    def stop(self):
        return self._stop

    @property
    def series(self):
        self._check()
        return self._series

    def _axis(self, first, stop):
        clock = self._ring._clock
        return UniformAxis(stop-first, clock.start, clock.step, offset=first)

    def _check(self):
        if self._closed:
            raise ScopeClosed("Stream lease expired.")
        self._ring._open()
        _check()

    def _motion_edges(self, first, edges):
        """Only move interior cuts. Each shift is at most 1/16 of either adjacent bin."""
        size = self._ring._size
        if not edges or len(edges) > 8192:
            return edges
        cuts = []
        prior = first
        for i, edge in enumerate(edges[:-1]):
            if min(edge-prior, edges[i+1]-edge) >= 8*size:
                cuts.append((edge+self.first+size//2)//size*size-self.first)
            else:
                cuts.append(edge)
            prior = edge
        return (*cuts, edges[-1])

    def refinement_bytes(self, pixels):
        """Maximum scratch for shared verified disk pages across one bounded refinement grid."""
        self._check()
        if type(pixels) is not int or pixels < 1:
            raise ValueError("Expected a positive physical column count.")
        r = self._ring
        if r._file is None or pixels > 8192:
            return 0
        live = (self.stop-1)//r._size - self.first//r._size + 1
        limit = min(256 << 20, r._group.limits.memory_bytes)
        return min(live, pixels+1, limit//r._length)*r._length

    def _level(self, window, pixels, count, limit, positive):
        """Bound one optional intermediate pass by input density and output capacity."""
        ring = self._ring
        current = window.pixels
        if not current or pixels < 8*current or not count:
            return 0
        width = min(4*current, (window.stop-window.first)//(8*ring._size+1),
                    (limit//count-2)//4)
        if width < 2*current:
            return 0
        with self._lock:
            self._check()
            for tree in ring._trees:
                root = tree.get(1)
                if root[4] or positive and root[0] <= 0:
                    return 0
        return width

    @contextmanager
    def _boundaries(self, first, edges, shared):
        """Share verified partial pages across channels only while the task can afford them."""
        r = self._ring
        pages = {}
        with ExitStack() as held:
            if shared and edges and len(edges) <= 8192 and r._file is not None:
                cuts = (self.first+i for i in (first, *edges))
                needed = {v//r._size for v in cuts if v % r._size}
                allowance = self.refinement_bytes(len(edges))
                task = _allocation.get()
                if task is not None:
                    allowance = min(allowance, task.available)
                count = min(len(needed), allowance//r._length)
                while count:
                    try:
                        held.enter_context(_buffers(r._group, count*r._length))
                    except (MemoryError, ResourceBusy):
                        count //= 2
                    else:
                        pages = dict.fromkeys(needed if count == len(needed) else sorted(needed)[:count])
                        break
            try:
                yield pages
            finally:
                pages.clear()

    def _grid(self, first, edges):
        """One physical cover for every continuous channel. Clipped bins use exact reads."""
        ring = self._ring
        size = ring._size
        left = first + self.first
        if not edges or len(edges) > 8192:
            return None
        base = 1 << (ring._pages-1).bit_length()
        grid = []
        for i, edge in enumerate(edges):
            if not i % 256:
                self._check()
            right = edge+self.first
            nodes = _cover((left+size-1)//size, right//size, ring._pages, base)
            if left % size or right % size:
                grid.append((left,right-1,None,None,nodes))
            else:
                grid.append((left,right-1,2*(left//size % ring._pages),
                             2*((right//size-1) % ring._pages)+1, nodes))
            left = right
        return grid

    def sample(self, name, sample_id):
        """Read one original value by absolute ID. Never alias an overwritten sample."""
        self._check()
        if type(sample_id) is not int or not self.first <= sample_id < self.stop:
            raise IndexError("Sample is outside the pinned interval.")
        return self.series.values(name)[sample_id-self.first]

    def batch(self, first, stop):
        """Detach a bounded archive packet with original native bits, including NaNs."""
        self._check()
        r = self._ring
        if (type(first) is not int or type(stop) is not int or not self.first <= first < stop <= self.stop
                or stop-first > r._batch):
            raise ValueError("Expected a live interval within the batch bound.")

        def read_page(page):
            with self._lock:
                self._check()
                return r._page(page)

        size = 2*(r._stride//r._size)*(stop-first)*len(r._names)
        with _buffers(r._group, size):
            return _detach(r, first, stop, read_page, self._check)

    def close(self):
        self._closed = True
        self._series.close()


@dataclass(slots=True)
class _Segment:
    start: int
    stop: int

    def extrema(self, values, left, right):
        return values.extrema(left, right)


def _parts(first, end, pages):
    """At most two physical intervals and their absolute page offsets."""
    left = first % pages
    count = end-first
    if count > 0:
        yield left, min(pages,left+count), first-left
        if left+count > pages:
            yield 0, left+count-pages, first-left+pages


def _cover(first, stop, pages, base):
    """Offsets of whole tree nodes, independent of channel and physical wrap."""
    nodes = []
    for a,b,_ in _parts(first, stop, pages):
        a += base
        b += base
        while a < b:
            if a & 1:
                nodes.append(2*a)
                a += 1
            if b & 1:
                b -= 1
                nodes.append(2*b)
            a >>= 1
            b >>= 1
    return nodes


class _Row:
    def __init__(self, snapshot, channel):
        self._snapshot = snapshot
        self._ring = snapshot._ring
        self._j = channel

    def __len__(self):
        return self._snapshot.stop-self._snapshot.first

    def _values(self, raw):
        r = self._ring
        p = self._j*r._stride
        return memoryview(raw)[p:p+r._stride].cast(r._fmt)

    def __iter__(self):
        # Scalar iteration (e.g. sum) used to route and lock a FIFO page
        # on every sample. Reuse the bounded slice reader, but never hold
        # its lock or a borrowed page while the consumer is suspended.
        check = self._snapshot._check
        for start in range(0, len(self), 128):
            for value in self[start:start+128]:
                check()
                yield value

    def __getitem__(self, item):
        r = self._ring
        with self._snapshot._lock:
            self._snapshot._check()
            if isinstance(item, slice):
                indices = range(*item.indices(len(self)))
                if indices.step != 1:
                    return tuple(self[i] for i in indices)
                first = self._snapshot.first + indices.start
                end = self._snapshot.first + indices.stop
                def samples():
                    for page in range(first//r._size, (end-1)//r._size+1):
                        self._snapshot._check()
                        base = page*r._size
                        raw = self._values(r._page(page))
                        yield from raw[max(0, first-base):end-base]
                return tuple(samples())
            i = index(item)
            if i < 0:
                i += len(self)
            if not 0 <= i < len(self):
                raise IndexError(item)
            page, pos = divmod(self._snapshot.first+i, r._size)
            return self._values(r._page(page))[pos]

    def _runs(self, first, stop, positive, limit):
        r, origin = self._ring, self._snapshot.first
        tree = r._trees[self._j]
        # Include the two possible off-screen neighbours when reconstructing gaps.
        left = origin+max(first-1, 0)
        right = origin+min(stop+1, len(self))
        start = left
        runs = []
        for a,b,offset in _parts(left//r._size, (right+r._size-1)//r._size, r._pages):
            for p in tree.special(a,b,positive):
                self._snapshot._check()
                page = offset+p
                base = page*r._size
                raw = r._page(page)
                flags = int.from_bytes(raw[-r._mask:], "little")
                values = self._values(raw)
                for i in range(max(0,left-base), min(r._size,right-base)):
                    value = values[i]
                    invalid = not isfinite(value) or positive and value <= 0
                    if invalid or flags and (flags >> i) & 1:
                        if start < base+i:
                            runs.append(_Segment(start-origin,base+i-origin))
                            if len(runs) > limit+2:
                                raise MemoryError("Too many FIFO gaps for this window.")
                        start = base+i+int(invalid)
        if start < right:
            runs.append(_Segment(start-origin,right-origin))
        return runs

    def curve(self, times, first, stop, edges, neighbors, remaining, m4, positive, grid, pages):
        with self._snapshot._lock:
            self._snapshot._check()
            tree = self._ring._trees[self._j]
            root = tree.get(1)
            if not grid or root[4] or (positive and root[0] <= 0):
                runs = self._runs(first, stop, positive, remaining)
                values = _Indexed(self, pages) if edges else self
                return _curve(times, values, runs, first, stop, edges, neighbors, remaining, m4)
            indexed = _Indexed(self, pages)
        # A read lease pins the generation. Other consumers only need to
        # serialize actual file reads, not the full tree walk and projection.
        return self._aligned(times, first, stop, neighbors, remaining, grid, indexed)

    def _aligned(self, times, first, stop, neighbors, limit, grid, indexed):
        tree = indexed.tree
        origin = self._snapshot.first
        positions, points = [], []
        low = high = indexed[first]
        if neighbors and first:
            positions.append(first-1)
            points.append((origin+first-1,indexed[first-1]))
        for k, (left, last, start, end, nodes) in enumerate(grid):
            if not k % 32:
                _check()
            if start is not None:
                minimum,a,maximum,b,head,tail = tree.aligned(start, end, nodes)
            else:
                minimum,a,maximum,b,_ = indexed.summary(left,last+1,nodes)
                head,tail = indexed[left-origin],indexed[last-origin]
            if minimum < low:
                low = minimum
            if maximum > high:
                high = maximum
            if a > b:
                a,b,minimum,maximum = b,a,maximum,minimum
            positions.append(left-origin)
            points.append((left,head))
            if left < a < last:
                positions.append(a-origin)
                points.append((a,minimum))
            if a < b < last:
                positions.append(b-origin)
                points.append((b,maximum))
            if last > left:
                positions.append(last-origin)
                points.append((last,tail))
            if len(points) > limit:
                raise MemoryError("Series window exceeds the point limit.")
        if times.start != 0 or times.step != 1 or type(times.step) is not int:
            points = [(times.start+at*times.step,y) for at,y in points]
        if neighbors and stop < len(self):
            positions.append(stop)
            points.append((times[stop],indexed[stop]))
        if len(points) > limit:
            raise MemoryError("Series window exceeds the point limit.")
        return SeriesCurve(tuple(positions),tuple(points),(low,high))


class _Indexed:
    """Exact boundary and extrema samples in RAM. Only partial leaves need backing data."""
    def __init__(self, row, pages):
        self.row = row
        self.ring = row._ring
        self.tree = self.ring._trees[row._j]
        self.origin = row._snapshot.first
        self.pages = pages

    def _page(self, page):
        raw = self.pages.get(page)
        if raw is None:
            with self.row._snapshot._lock:
                self.row._snapshot._check()
                raw = self.ring._page(page)
            if page in self.pages:
                self.pages[page] = raw
        return raw

    def __getitem__(self, i):
        r, t = self.ring, self.tree
        at = self.origin+i
        page, pos = divmod(at, r._size)
        p = page % r._pages
        if pos == 0:
            return t.end(2*p)
        if pos == r._size-1:
            return t.end(2*p+1)
        lo, i, hi, j, _ = t.get(t.base+p)
        if i == at:
            return lo
        if j == at:
            return hi
        return self.row._values(self._page(page))[pos]

    def extrema(self, left, right):
        start, end = left+self.origin, right+self.origin
        size = self.ring._size
        nodes = _cover((start+size-1)//size, end//size, self.ring._pages, self.tree.base)
        best = self.summary(start, end, nodes)
        return best[1]-self.origin, best[3]-self.origin

    def summary(self, start, end, nodes):
        """Exact range over full nodes and at most two partial pages."""
        size = self.ring._size
        best = (0,-1,0,-1,0)
        for node in nodes:
            best = _merge(best, self.tree.get(node//2))
        head = min(end, start + (-start) % size)
        tail = max(head, end - end % size)
        if start < head:
            best = self._partial(start, head, best)
        if tail < end:
            best = self._partial(tail, end, best)
        return best

    def _partial(self, start, end, best):
        tree, r = self.tree, self.ring
        page, left = divmod(start, r._size)
        p = page % r._pages
        leaf = tree.get(tree.base+p)
        if not leaf[4]:
            # A full-page extremum outside the cut is safe only when it
            # cannot beat an already visible sample, including earlier ties.
            lo, i, hi, j, _ = leaf
            if ((start <= i < end or best[1] >= 0 and (best[0],best[1]) <= (lo,i)) and
                    (start <= j < end or best[3] >= 0 and (best[2],-best[3]) >= (hi,-j))):
                return _merge(best, leaf)
        values = self.row._values(self._page(page))
        origin = start-left
        right = end-origin
        stride = tree.stride
        if stride and not leaf[4]:
            head = left + (-left) % stride
            tail = right - right % stride
            if head < tail:
                if left < head:
                    best = _merge(best, _summary(tuple(values[left:head]),start,False,False))
                cursor = 2*(r._slot(p)*tree.pairs + head//stride)
                offsets = tree.offsets
                for k, pos in enumerate(range(head,tail,stride)):
                    if k and not k % 256:
                        _check()
                    i,j = pos+offsets[cursor], pos+offsets[cursor+1]
                    best = _merge(best, (values[i],origin+i,values[j],origin+j,0))
                    cursor += 2
                left = tail
        if left < right:
            best = _merge(best, _summary(tuple(values[left:right]),origin+left,False,False))
        return best
