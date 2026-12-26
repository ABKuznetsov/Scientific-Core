"""Adaptive view preparation over one immutable generation of a scene."""
from array import array
from collections.abc import Sequence
from concurrent import futures
from contextlib import ExitStack
from contextvars import Context
from dataclasses import dataclass
from operator import index
from queue import SimpleQueue
from statistics import median
from struct import Struct
import sys

from ..data import BufferPool, BufferSnapshot
from ..lifecycle import ScopeClosed
from ..resources import ResourceBusy, Resources, discover
from .navigation import _Navigation
from .scene import InstanceBatch, SceneDraw, SceneFrame, SceneModel, SceneView


_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class _Quality:
    level: int
    fast: int = 0

    def adjust(self, sample, timing, render_ms=0):
        factor = timing.response(sample, render_ms)
        if factor <= .5:
            return _Quality(0)
        if factor < 1:
            return _Quality(max(0, self.level - 1))
        if factor > 1 and self.level < 2:
            if self.fast >= 2:
                return _Quality(self.level + 1)
            return _Quality(self.level, self.fast + 1)
        return _Quality(self.level)


class _Width:
    """Compare motion preparation times, excluding pool startup and rendering."""

    def __init__(self, budget):
        self.budget = budget
        self.baseline = None
        self.samples = []
        self.cooldown = 0

    def observe(self, slots, elapsed):
        if self.cooldown:
            self.cooldown -= 1
            return
        if (slots == 1) != (self.baseline is None):
            return  # A previous dispatch, cold pool or contention changed the granted width.
        self.samples.append(elapsed)
        if len(self.samples) < 3:
            return
        cost = median(self.samples)
        self.samples.clear()
        if slots == 1:
            if cost > .6 * self.budget:
                self.baseline = cost
        elif cost >= .9 * self.baseline or cost < .25 * self.budget:
            # Release spare capacity when a wider grant did not pay for itself.
            self.baseline = None
            self.cooldown = 30


def _encode(node, leaves):
    """Only numeric bounds and contiguous leaf ranges cross interpreter boundaries."""
    start = len(leaves)
    if isinstance(node, InstanceBatch):
        leaves.append(node)
        children = ()
    else:
        children = (_encode(node.left, leaves), _encode(node.right, leaves))
    return node.lower, node.upper, start, len(leaves), children


def _tiles(node, limit):
    _, _, first, stop, children = node
    if stop - first <= limit:
        yield node
    else:
        for child in children:
            yield from _tiles(child, limit)


def _install(tiles):
    # Runs only inside a dedicated, isolated interpreter. No host buffers or callbacks.
    import __main__
    __main__._scene_tiles = tiles


@dataclass(slots=True)
class _Cursor:
    """A process-shared offset. One frame at a time owns this scene's pool."""
    offset: object
    limit: int

    def get_nowait(self):
        with self.offset.get_lock():
            index = self.offset.value
            self.offset.value += 1
        return index if index < self.limit else None


def _install_process(tiles, cursor, payload):
    from .scene_tiles import attach
    global _process_tiles, _process_cursor, _process_table
    _process_tiles, _process_cursor = tiles, cursor
    _process_table = attach(payload)


def _process_ranges(planes, lane):
    return _ranges(_process_tiles, planes, lane, 1, _process_cursor, None, _process_table)


def _ranges(tiles, planes, first, block, pending, check, table):
    # The complete numerical kernel also runs inside an isolated interpreter.
    # It requires neither an application import nor access to the owner's path.
    if table is not None:
        from .scene_tiles import _NODE

    def _clip(visit, node, planes, spans):
        if table is None:
            lower, upper, first, stop, children = node
        else:
            row = _NODE.unpack_from(table, node * _NODE.size)
            lower, upper, first, stop = row[:3], row[3:6], row[6], row[7]
            children = row[8:] if row[8] else ()
        pending = []
        for plane in planes:
            a, b, c, d = plane
            # Same corner, summation order and strict boundary as SceneModel.frame.
            if d + sum((a * (upper[0] if a > 0 else lower[0]),
                        b * (upper[1] if b > 0 else lower[1]),
                        c * (upper[2] if c > 0 else lower[2]))) < 0:
                return
            if children:
                near = d + sum((a * (lower[0] if a > 0 else upper[0]),
                                b * (lower[1] if b > 0 else upper[1]),
                                c * (lower[2] if c > 0 else upper[2])))
                if not near >= 0:
                    pending.append(plane)
        if not pending:
            spans.append((first, stop))
            return
        for child in children:
            visit(visit, child, pending, spans)

    if tiles is None:
        import __main__
        tiles = __main__._scene_tiles
    spans = []
    while first is not None:
        for i in range(first, min(first + block, len(tiles))):
            if check is not None:
                check()
            _clip(_clip, tiles[i], planes, spans)
        first = pending.get_nowait() if pending is not None else None
    return spans


_CODE = Struct("=I")


@dataclass(frozen=True, slots=True, eq=False)
class _Draws(Sequence):
    """Keep the snapshot pinned even if only an iterator survives."""
    _payload: bytes | BufferSnapshot
    _draws: tuple

    def __len__(self):
        return len(self._payload) // _CODE.size

    def _storage(self):
        return self._payload if isinstance(self._payload, bytes) else self._payload._data

    def __getitem__(self, pos):
        if isinstance(pos, slice):
            return tuple(self[i] for i in range(*pos.indices(len(self))))
        pos = index(pos)
        if pos < 0:
            pos += len(self)
        if not 0 <= pos < len(self):
            raise IndexError(pos)
        return self._draws[_CODE.unpack_from(self._storage(), pos * _CODE.size)[0]]

    def __iter__(self):
        for i in memoryview(self._storage())[:len(self._payload)].cast("I"):
            yield self._draws[i]

    def __eq__(self, other):
        if not isinstance(other, (tuple, _Draws)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))

    def __hash__(self):
        return hash(tuple(self))


class _SceneIndex:
    def __init__(self, scene, width, backend, buffers, group, memory_bytes):
        leaves = []
        self.tiles = tuple(tile for root in scene._roots.values()
                           for tile in _tiles(_encode(root, leaves), 256))
        self.detail = scene._detail
        self.draws = tuple(tuple(SceneDraw(batch, level) for batch in leaves) for level in _LEVELS)
        self.counts = [0]
        self.radii = []
        for batch in leaves:
            self.counts.append(self.counts[-1] + len(batch.instances))
            self.radii.append(batch.max_radius)
        self.uniform = len(set(self.radii)) <= 1
        self.width = min(width, max(1, len(leaves) // 2048))
        self.pool = None
        self.cursor = None
        self._table = self._codes = self._buffers = None
        self.buffer_hits = self.buffer_fallbacks = 0
        self._single = buffers == 1
        self._lifetime = ExitStack()
        self.backend = "serial"
        reserved = 0
        try:
            if buffers and leaves:
                capacity = _CODE.size * len(leaves)
                reserved = capacity * (buffers + 1)
                if group is not None:
                    self._lifetime.enter_context(group.reserve(Resources(memory_bytes=capacity)))
                self._codes = memoryview(array("I", range(len(leaves))))
                pool = (group.buffer_pool(capacity, count=buffers) if group is not None
                        else BufferPool(capacity, count=buffers))
                self._buffers = self._lifetime.enter_context(pool)
            if backend == "shared" and self.width < 2:
                raise ValueError("Shared clipping requires two usable slots and at least 4096 batches.")
            if self.width > 1:
                self._start_pool(backend, group)
            if backend == "shared":
                from .scene_tiles import storage_bytes
                reserved += storage_bytes(len(self._table))
            if group is not None and memory_bytes + reserved > group.limits.memory_bytes:
                raise BufferError("Insufficient memory for the index and a preview.")
        except BaseException:
            self.close()
            raise
        # A cold interpreter can take much longer than a display period. Only
        # a stationary view may introduce a new interpreter during navigation.
        self.ready_width = 1 if self.backend in ("interpreters", "processes", "shared") else self.width

    def _start_pool(self, backend, group):
        if backend in ("processes", "shared"):
            from multiprocessing import get_context
            from .scene_tiles import install
            self.tiles, self._table, payload = install(self.tiles, backend == "shared", group, self._lifetime)
            context = get_context("spawn")
            self.backend = backend
            self.cursor = _Cursor(context.Value("q", 0), len(self.tiles))
            self.pool = futures.ProcessPoolExecutor(max_workers=self.width - 1, mp_context=context,
                                                   initializer=_install_process,
                                                   initargs=(self.tiles, self.cursor, payload))
        elif not getattr(sys, "_is_gil_enabled", lambda: True)():
            self.backend = "threads"
            self.pool = futures.ThreadPoolExecutor(max_workers=self.width - 1)
        elif hasattr(futures, "InterpreterPoolExecutor"):
            self.backend = "interpreters"
            self.pool = futures.InterpreterPoolExecutor(max_workers=self.width - 1,
                                                       initializer=_install, initargs=(self.tiles,))
        else:
            self.width = 1

    def _visible(self, ctx, planes):
        width = ctx.slots
        if not planes:
            return [(0, len(self.radii))]
        if width == 1:
            return _ranges(self.tiles, planes, 0, len(self.tiles), None, ctx.checkpoint, self._table)
        # Each lane starts with its own block, then pulls from a bounded common queue.
        if self.cursor is not None:
            block, pending = 1, self.cursor
            pending.offset.value = width
        else:
            tiles = None if self.backend == "interpreters" else self.tiles
            if tiles is None:
                from concurrent.interpreters import create_queue
                pending = create_queue()
            else:
                pending = SimpleQueue()
            block = max(1, (len(self.tiles) + width * 6 - 1) // (width * 6))
            for start in range(width * block, len(self.tiles), block):
                pending.put_nowait(start)
            for _ in range(width):
                pending.put_nowait(None)
        jobs = []
        with ctx.reserve_threads(width):
            try:
                for lane in range(1, width):
                    ctx.checkpoint()
                    if self.cursor is not None:
                        job = Context().run(self.pool.submit, _process_ranges, planes, lane)
                    else:
                        job = Context().run(self.pool.submit, _ranges, tiles, planes,
                                            lane * block, block, pending, None, None)
                    jobs.append(job)
                spans = _ranges(self.tiles, planes, 0, block, pending, ctx.checkpoint, self._table)
                for job in jobs:
                    spans.extend(job.result())
                ctx.checkpoint()
            finally:
                # A cancelled or failed lane must not outlive the parent's grant.
                for job in jobs:
                    job.cancel()
                if jobs:
                    futures.wait(jobs)
        self.ready_width = max(self.ready_width, width)
        spans.sort()
        return spans

    def frame(self, ctx, view, limit, selected):
        spans = self._visible(ctx, view.planes)
        scale = view.pixels_per_unit
        fixed = None
        if self.detail != "auto":
            fixed = _LEVELS.index(self.detail)
        elif limit == 0 or not self.radii:
            fixed = 0
        elif self.uniform:
            radius = self.radii[0] * scale
            fixed = min(limit, 0 if radius < 3 else 1 if radius < 12 else 2)
        if self._buffers is not None and fixed is not None:
            if self._buffers.available:
                try:
                    with self._buffers.writer() as writer:
                        writer._fill_ranges(self._codes, spans, ctx.checkpoint)
                        counts = self.counts
                        count = sum(counts[stop] - counts[first] for first, stop in spans)
                        snapshot = writer.finish()
                except ResourceBusy as error:
                    if error.resource != "memory_bytes":
                        raise
                else:
                    self.buffer_hits += 1
                    payload = bytes(snapshot) if self._single else snapshot
                    return SceneFrame(_Draws(payload, self.draws[fixed]), selected, count)
            self.buffer_fallbacks += 1
        draws, count = [], 0
        for n, (first, stop) in enumerate(spans):
            if n % 64 == 0:
                ctx.checkpoint()
            count += self.counts[stop] - self.counts[first]
            if fixed is not None:
                draws.extend(self.draws[fixed][first:stop])
            else:
                for i in range(first, stop):
                    if i % 1024 == 0:
                        ctx.checkpoint()
                    radius = self.radii[i] * scale
                    level = min(limit, 0 if radius < 3 else 1 if radius < 12 else 2)
                    draws.append(self.draws[level][i])
        return SceneFrame(tuple(draws), selected, count)

    def close(self):
        try:
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool = None
        finally:
            self.cursor = self._table = self._codes = self._buffers = None
            self.tiles = self.draws = self.counts = self.radii = ()
            self._lifetime.close()


class SceneNavigation(_Navigation):
    """Own one static scene generation. The host retains camera transforms and renderer."""

    def __init__(self, scene, *, current=None, resource_group=None, memory_bytes=0,
                 max_slots=None, backend="auto", target_ms="auto", settle_ms=80,
                 refresh_hz=60, min_fps=30, buffers=0):
        if type(scene) is not SceneModel:
            raise TypeError("Expected a SceneModel.")
        if scene._items is None:
            raise ScopeClosed("Scene is closed.")
        if backend not in ("auto", "processes", "shared") or backend != "auto" and resource_group is None:
            raise ValueError("Process backends require an explicit resource group.")
        if type(buffers) is not int or not 0 <= buffers <= 3:
            raise ValueError("Expected zero to three staging buffers.")
        if max_slots is not None and (type(max_slots) is not int or max_slots < 1
                                      or max_slots > 1 and resource_group is None):
            raise ValueError("Multiple CPU slots require a resource group.")
        super().__init__(current=current, resource_group=resource_group, memory_bytes=memory_bytes,
                         target_ms=target_ms, settle_ms=settle_ms, refresh_hz=refresh_hz, min_fps=min_fps)
        self._scene, self._generation = scene, scene._generation
        self._detail = _Quality(1 if self._timing else 0)
        try:
            width = 1
            if resource_group is not None and max_slots != 1:
                cpu = discover().devices[0]
                cores = cpu.usable_cores or cpu.logical_cores or 1
                width = min(max_slots or 4, resource_group.limits.slots, max(1, cores - 1))
            self._index = _SceneIndex(scene, width, backend, buffers, resource_group, memory_bytes)
            self._auto = None
            if max_slots is None and backend == "auto" and self._timing and self._index.width > 1:
                self._auto = _Width(self._timing.target_ms)
            if self._queue._lifetime is not None:
                self._queue._lifetime.defer(self._index.close)
        except BaseException:
            self._queue.close()
            if hasattr(self, "_index"):
                self._index.close()
            raise

    @property
    def buffer_usage(self):
        """Buffered frames and exhausted-pool fallbacks, including discarded preparations."""
        return self._index.buffer_hits, self._index.buffer_fallbacks

    @property
    def backend(self):
        """Available clipping backend. The actual width is on each delivered result."""
        return self._index.backend

    @property
    def max_slots(self):
        return self._index.width

    def _source_current(self):
        return (self._scene is not None and self._scene._items is not None
                and self._scene._generation == self._generation)

    def _check_view(self, view):
        if not self._source_current():
            self.cancel()
            raise ScopeClosed("Scene generation changed. Bind a new navigation controller.")
        if type(view) is not SceneView:
            raise TypeError("Expected a SceneView.")
        for key in view.selected:
            if key not in self._scene._items:
                raise KeyError(key)

    def _prepare(self, view, final):
        index = self._index
        selected = tuple(self._scene._items[key] for key in view.selected)
        pressure = self._group is not None and self._group.pressure
        if pressure and not final:
            self._detail = _Quality(0)
        limit = 2 if final else self._detail.level
        width = index.width if final else index.ready_width
        if not view.planes or pressure or self._auto is not None and self._auto.baseline is None:
            width = 1
        return lambda ctx: index.frame(ctx, view, limit, selected), width

    def poll(self):
        """Return at most one frame and adapt future CPU requests from successful motion samples."""
        reply = super().poll()
        if (self._auto is not None and reply is not None and not reply.final
                and reply.view.planes and not self._group.pressure):
            self._auto.observe(reply.slots, reply.prepare_ms)
        return reply

    def close(self):
        super().close()
        self._index.close()
        self._scene = None
