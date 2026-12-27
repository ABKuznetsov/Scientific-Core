"""Bounded volatile input for one durable recorder. The journal owns receipts."""
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import Context
from dataclasses import dataclass, replace
from math import ceil
from threading import Condition, Event, Lock, Thread, TIMEOUT_MAX
from time import perf_counter_ns

from ..lifecycle import ScopeClosed, _check_shutdown
from ..resources import MachineError, ResourceBusy, Resources, StorageQuotaExceeded
from ..resources.policy import monotonic
from ..resources.recording_memory import _SourceMinimum
from ..runtime.diagnostics import _counters, _phase, _queued_trace, _worker_trace
from .record_log import RecordingCorrupt, RecordingIOError
from .streams import StreamConflict, StreamGap, _position


def _packet_limits(count, minimum, maximum):
    if type(count) is str and count == "auto":
        low = 1 if minimum is None else minimum
        high = 256 if maximum is None else maximum
        if type(low) is not int or type(high) is not int or not 1 <= low <= high <= 65536:
            raise ValueError("Expected automatic queue limits of 1 to 65536 packets in ascending order.")
        return low, high
    if type(count) is not int or not 0 <= count <= 65536:
        raise ValueError("Expected 0 to 65536 volatile packets or 'auto'.")
    if minimum is not None or maximum is not None:
        raise ValueError("Queue limits require automatic sizing.")
    return count, None


@dataclass(frozen=True, slots=True)
class SourceBufferStatus:
    """Source-side volatile prefix. Transfer latency includes time waiting for ingress."""
    captured: int
    capacity: int
    pending_packets: int
    peak_packets: int
    pending_bytes: int
    reserved_bytes: int
    refusals: int
    minimum_packets: int
    ceiling_packets: int
    target_packets: int
    peak_capacity: int
    packets_per_second: float
    transfer_seconds: float
    reason: str
    automatic_minimum: bool = False
    recommended_minimum_packets: int = 1
    peak_minimum_packets: int = 1
    received_bytes: int = 0
    released_bytes: int = 0


@dataclass(frozen=True, slots=True)
class IngressSizing:
    """Last automatic decision. Measured values are local to this open recorder."""
    ceiling_packets: int
    target_packets: int
    memory_limit_packets: int
    peak_capacity: int
    packets_per_second: float
    write_seconds: float
    reason: str


@dataclass(frozen=True, slots=True)
class RecordingIngressStatus:
    """Positions are exclusive. Only registered is a local durable acknowledgement."""
    submitted: int
    registered: int
    capacity: int
    pending_packets: int
    peak_packets: int
    pending_bytes: int
    reserved_bytes: int
    refusals: int
    waiting: str | None
    error: str | None
    sizing: IngressSizing | None = None
    source: SourceBufferStatus | None = None
    reclaimed_bytes: int = 0
    reclaim_reason: str | None = None


class _Depth:
    """One bounded arrival window and a decaying high-water mark for durable writes."""
    def __init__(self, run, reservation, ceiling, slot, floor=1):
        self.lease = reservation
        self.slot = slot
        self.ceiling = ceiling
        self.floor = floor
        self.margin = run._scheduler._archive_working_bytes()
        self.arrivals = deque(maxlen=9)
        self.rate = self.latency = 0.
        self.started = None
        self.target = self.limit = self.peak = floor
        self.reason = "initial"

    def accepted(self, now):
        self.arrivals.append(now)
        elapsed = now - self.arrivals[0]
        if elapsed > 0:
            self.rate = (len(self.arrivals) - 1) / elapsed

    def written(self):
        self.latency = max(self.latency * .97, monotonic() - self.started)
        self.started = None

    def snapshot(self):
        return IngressSizing(self.ceiling, self.target, self.limit, self.peak,
                             self.rate, self.latency, self.reason)

    def _forecast(self, occupied):
        # Cover the very first stall, even before its receipt exists.
        age = 0. if self.started is None else monotonic() - self.started
        forecast = 2 + ceil(1.25 * self.rate * max(self.latency, age))
        backlog = 1 + ceil(1.25 * occupied)
        if forecast >= max(4, backlog):
            return forecast, "write"
        if backlog > 4:
            return backlog, "backlog"
        return 4, "initial"

    def adjust(self, queue, *, idle=False, pressure=False, peer=None, incoming=0):
        # Called with the FIFO condition held. Never wait here for another UARM owner.
        group = queue.run._group
        lock = group._host._lock
        if not lock.acquire(blocking=False):
            self.reason = "ledger_busy"
            return
        try:
            if group._stopped:
                return
            current = queue.capacity
            occupied = len(queue.pending)
            source = isinstance(queue, _Source)
            pressure = pressure or group.pressure == "memory"
            if source and queue.minimum and (idle or pressure):
                queue.minimum.reset()
                self.floor = 1
            # The queues share one charge and a condition. At handoff the prefix
            # moves under this same condition, so its slots can travel with it.
            movable = 0
            if peer is not None and peer.depth:
                movable = peer.capacity - max(peer.depth.floor, len(peer.pending) - incoming)
            free = group.memory_status()["free_bytes"]
            extra = (free - self.margin) // self.slot
            # A sibling taking the archive margin must not revoke funded source
            # slots. Require the margin for new bytes, not for a handoff.
            if peer is not None:
                extra = max(0, extra)
            self.limit = max(self.floor, current + movable + extra)
            if idle:
                self.arrivals.clear()
                self.rate = 0.
                self.target, self.reason = self.floor, "idle"
            else:
                self.target, self.reason = self._forecast(occupied)
                if self.reason == "write" and source:
                    self.reason = "transfer"
                if occupied + incoming > self.target:
                    self.target, self.reason = occupied + incoming, "handoff"
            desired = max(self.floor, self.target)
            if desired > self.ceiling:
                desired, self.reason = self.ceiling, "ceiling"
            if desired > self.limit:
                desired, self.reason = self.limit, "memory"
            # A source draining its own FIFO after backpressure can briefly look
            # orders of magnitude faster than its sustained rate. Grow with demand.
            growth_limit = max(current, 8, 2 * (occupied + 1), occupied + incoming)
            if desired > growth_limit:
                desired, self.reason = growth_limit, "burst"
            if pressure:
                desired, self.reason = self.floor, "pressure"
            elif (source and occupied == current and current < self.ceiling
                  and self.limit <= current and group._host._source_buffers.borrow(queue, monotonic(), free)):
                self.limit = queue.capacity
                self.peak = max(self.peak, queue.capacity)
                self.reason = "shared"
                return
            # Hysteresis applies only to spare capacity, never to a memory warning.
            if (desired < current < desired * 2 and current <= self.limit
                    and self.reason not in ("idle", "pressure")):
                return
            desired = max(occupied, desired)
            if current == desired:
                return
            growth = desired - current
            # Move existing places first at handoff. On capture preserve the
            # writer's headroom unless new RAM is unavailable.
            needed = growth if incoming else growth - max(0, extra)
            borrowed = min(movable, max(0, needed))
            delta = (growth - borrowed) * self.slot
            if delta:
                request = self.lease.request
                self.lease.resize(replace(request, memory_bytes=request.memory_bytes + delta))
            if borrowed:
                peer.capacity -= borrowed
                peer.reserved -= borrowed * self.slot
            queue.capacity = desired
            queue.reserved = desired * self.slot
            self.peak = max(self.peak, desired)
        finally:
            lock.release()


class _Source:
    """Packets sealed by the source callback, waiting for the owner's next poll."""
    def __init__(self, run, reservation, slot, capacity, ceiling, automatic_minimum):
        self.run = run
        self.capacity = capacity
        self.reserved = capacity * slot
        self.pending = deque()
        self.peak = self.size = self.refusals = 0
        self.depth = _Depth(run, reservation, ceiling, slot, capacity) if ceiling else None
        self.minimum = _SourceMinimum() if ceiling and automatic_minimum else None
        self.received = self.released = 0

    def observe(self, now):
        if self.minimum and self.run._group.pressure != "memory":
            self.minimum.observe(now, self.depth, len(self.pending), self.capacity)

    def status(self, captured):
        d = self.depth
        floor = d.floor if d else self.capacity
        return SourceBufferStatus(
            captured, self.capacity, len(self.pending), self.peak, self.size, self.reserved,
            self.refusals, floor, d.ceiling if d else self.capacity,
            d.target if d else self.capacity, d.peak if d else self.capacity,
            d.rate if d else 0., d.latency if d else 0., d.reason if d else "fixed",
            self.minimum is not None, self.minimum.target if self.minimum else floor,
            self.minimum.peak if self.minimum else floor, self.received, self.released)


def _failure(exc):
    # Keep neither traceback frames nor a mutable exception shared by waiters.
    if isinstance(exc, StorageQuotaExceeded):
        return "storage_quota", StorageQuotaExceeded, (exc.requested, exc.available)
    if isinstance(exc, RecordingIOError):
        return exc.code, RecordingIOError, (exc.code,)
    if isinstance(exc, RecordingCorrupt):
        return "corrupt", RecordingCorrupt, (str(exc),)
    if isinstance(exc, MachineError):
        return exc.code, type(exc), (str(exc),)
    return "writer_failed", RecordingIOError, ("writer_failed",)


class _Ingress:
    """One writer, one ordered prefix, no journal locks on the enqueue path."""
    def __init__(self, run, reservation, slot, capacity, ceiling, source_capacity, source_ceiling,
                 automatic_minimum):
        self.run = run
        self.slot = slot
        self.lease = reservation
        self.reclaimed = 0
        self.reclaim_reason = None
        self.capacity = capacity
        self.reserved = capacity * slot
        self.depth = _Depth(run, reservation, ceiling, slot) if ceiling else None
        self.upstream = (_Source(run, reservation, slot, source_capacity, source_ceiling, automatic_minimum)
                         if source_capacity else None)
        self.submitted = self.registered = run._log.state.registered
        self.pending = deque()
        self.peak = self.size = self.refusals = 0
        self.waiting = self.failure = None
        self._last_flush = None
        self.changed = Condition()
        self.source = Lock()
        self.stop = Event()
        self.worker = Thread(target=self._traced_loop, args=(_queued_trace(),),
                             name="scientific-core-ingress", daemon=True)
        scope = run._group._scope
        with scope._guard():
            scope.on_stop(self._stop)
            scope.on_drain(self._join)
            if source_ceiling or ceiling:
                host = run._group._host
                with host._lock:
                    host._source_buffers.members.append(self)
            # Do not keep the opening task's context alive on inheriting runtimes.
            Context().run(self.worker.start)

    def spare_slots(self, now=None):
        """Caller holds the host ledger and this recorder's condition, never a journal lock."""
        if self.stop.is_set() or self.run._group._stopped or self.source.locked() or self.failure:
            return 0
        if now is not None and self.upstream and self.upstream.minimum:
            self.upstream.minimum.decay(now, self.upstream.depth)
        return sum(q.capacity - max(q.depth.floor, len(q.pending))
                   for q in (self, self.upstream) if q and q.depth)

    def return_slots(self, count, purpose):
        """Release only planned surplus. Keep the source's callback reserve first."""
        if purpose is not None:
            self.reclaimed += count * self.slot
            self.reclaim_reason = purpose
        for queue in (self, self.upstream):
            if not queue or not queue.depth or not count:
                continue
            spare = queue.capacity - max(queue.depth.floor, len(queue.pending))
            take = min(count, spare)
            queue.capacity -= take
            queue.reserved -= take * queue.depth.slot
            count -= take
            if take and purpose is not None:
                queue.depth.reason = "reclaimed"
        if purpose is None:
            self.upstream.depth.reason = "donated"

    def _open(self):
        if self.stop.is_set() or self.run._group._stopped:
            raise ScopeClosed("Recording input closed.")

    def _check_failure(self):
        if self.failure:
            _, kind, args = self.failure
            raise kind(*args)

    def _captured(self):
        if self.upstream and self.upstream.pending:
            return self.upstream.pending[-1][1]
        return self.submitted

    def has_pending(self):
        with self.changed:
            return self.registered != self._captured()

    @contextmanager
    def writing(self, *, direct=False):
        # A concurrent producer must never wait for a synchronous commit.
        if not self.source.acquire(blocking=False):
            raise ResourceBusy("recording_writer")
        try:
            with self.changed:
                self._open()
                if direct and self.has_pending():
                    raise ResourceBusy("ingress")
                self._check_failure()
            yield
            if direct:
                with self.changed:
                    self.registered = self.submitted = self.run._log.state.registered
                    self.changed.notify_all()
        finally:
            self.source.release()

    def enqueue(self, channels, first, breaks, *, capture=False):
        queue = self.upstream if capture else self
        if queue is None:
            raise ValueError("Enable source_packets when opening the recording.")
        peer = self if capture else None
        with self.writing():
            with self.changed:
                cursor = self._captured()
                if not capture and cursor != self.submitted:
                    raise ResourceBusy("source_buffer")
                if first > cursor:
                    raise StreamGap(cursor, first)
                if first < cursor:
                    raise StreamConflict("Position already submitted. Check the registered cursor.")
                if not queue.depth and len(queue.pending) >= queue.capacity:
                    queue.refusals += 1
                    raise ResourceBusy("source_buffer" if capture else "ingress")
                if not self.run._log.state.connected:
                    raise RecordingIOError("disconnected")
            # The producer scratch is charged at open. Seal and validate the packet
            # there before changing any queue reservation, including a peer's.
            end, payload = self.run._pack(channels, first, breaks)
            with self.changed:
                self._open()
                self._check_failure()
                if queue.depth:
                    queue.depth.adjust(queue, peer=peer)
                if len(queue.pending) >= queue.capacity:
                    queue.refusals += 1
                    raise ResourceBusy("source_buffer" if capture else "ingress")
                now = monotonic() if queue.depth or capture else None
                if queue.depth:
                    queue.depth.accepted(now)
                    if capture and not queue.pending:
                        queue.depth.started = now
                if capture:
                    queue.pending.append((first, end, payload, now))
                    queue.observe(now)
                else:
                    self.pending.append((first, end, payload))
                    self.submitted = end
                    self.changed.notify_all()
                queue.peak = max(queue.peak, len(queue.pending))
                queue.size += len(payload)
                return end

    def status(self):
        with self.changed:
            self._open()
            return RecordingIngressStatus(self.submitted, self.registered, self.capacity,
                                          len(self.pending), self.peak, self.size, self.reserved,
                                          self.refusals, self.waiting, self.failure[0] if self.failure else None,
                                          self.depth.snapshot() if self.depth else None,
                                          self.upstream.status(self._captured()) if self.upstream else None,
                                          self.reclaimed, self.reclaim_reason)

    def service(self):
        """One bounded ownership transfer. Never copy payloads or wait for the journal."""
        src = self.upstream
        pressure = (self.depth or (src and src.depth)) and self.run._group.pressure == "memory"
        if not src and not pressure:
            return
        with self.changed:
            # An enqueue can own a slot while copying outside the condition.
            if self.stop.is_set():
                return
            packing = self.source.locked()
            if src and src.minimum:
                src.minimum.decay(monotonic(), src.depth)
            if pressure and not packing:
                for queue in (src, self):
                    if queue and queue.depth:
                        queue.depth.adjust(queue, pressure=True)
            if not src or not src.pending or self.failure:
                return
            src.observe(monotonic())
            count = min(64, len(src.pending))
            if self.depth and not pressure:
                self.depth.adjust(self, peer=None if packing else src, incoming=count)
            count = min(count, self.capacity - len(self.pending))
            if not count:
                return
            now = monotonic()
            for _ in range(count):
                first, end, payload, arrived = src.pending[0]
                self.pending.append((first, end, payload))
                src.pending.popleft()
                src.size -= len(payload)
                self.size += len(payload)
                self.submitted = end
                if self.depth:
                    self.depth.accepted(arrived)
                if src.depth:
                    src.depth.latency = max(src.depth.latency * .97, now - arrived)
            if src.depth:
                src.depth.started = src.pending[0][3] if src.pending else None
            self.peak = max(self.peak, len(self.pending))
            self.changed.notify_all()

    def wait(self, stop, timeout):
        _position(stop)
        if type(timeout) not in (int, float) or not 0 <= timeout <= TIMEOUT_MAX:
            raise ValueError("Expected a bounded nonnegative timeout.")
        with self.changed:
            self._open()
            if stop > self._captured():
                raise ValueError("Cannot wait for a position that has not been received.")
            self.changed.wait_for(lambda: self.registered >= stop or self.failure or self.stop.is_set(),
                                  timeout)
            self._open()
            if self.registered >= stop:
                return True
            self._check_failure()
            return False

    def retry(self):
        with self.changed:
            self._open()
            if not self.failure:
                raise ValueError("No failed input to retry.")
            self.run._log._open()  # an uncertain commit requires reopening first
            self.failure = None
            self.changed.notify_all()

    def _write_head(self, limit):
        with self.changed:
            if not self.pending or self.stop.is_set():
                return 0
            row = self.pending[0]
            following = tuple(self.pending[i] for i in range(1, min(limit, len(self.pending))))
            self.waiting = None
            if self.depth:
                self.depth.started = monotonic()
        # Include the in-flight packet in capacity until the durable receipt.
        try:
            end = self.run._write_packed(*row, write_timeout=.004, following=following)
        except BaseException:
            with self.changed:
                if self.depth:
                    self.depth.started = None
            raise
        with self.changed:
            if self.depth:
                self.depth.written()
            count = 0
            while self.registered < end:
                _, self.registered, payload = self.pending.popleft()
                self.size -= len(payload)
                count += 1
            self._last_flush = monotonic()
            self.changed.notify_all()
        return count

    def _pace(self):
        # Spend only the unused part of the interval since publication.
        # One wait per successful flush, never per retry. No UARM grant,
        # writer or journal lock is held. A burst can wake the writer early.
        machine = self.run._group.machine
        last, self._last_flush = self._last_flush, None
        if last is None or machine is None or self.slot > 64 << 10:
            return
        lane = self.run._lane
        gap = machine._write_spacing(lane.commit_seconds)
        if not gap or lane.blocked or getattr(self.run._log, "_claim", None):
            return
        target = min(4, 1 + (64 << 10) // self.slot)
        with self.changed:
            def ready():
                return (self.stop.is_set() or lane.blocked or len(self.pending) >= target
                        or len(self.pending) * 4 >= self.capacity * 3)

            delay = last + gap - monotonic()
            if delay > 0 and not ready():
                with _phase("recording_pace"):
                    self.changed.wait_for(ready, delay)

    def _drain_limit(self):
        # Snapshot ready packets without holding the ingress lock during admission.
        with self.changed:
            depth, capacity = len(self.pending), self.capacity
        machine = self.run._group.machine
        _, waiting, protected = machine._contention() if machine else (False, False, False)
        if protected or (machine and machine._pressure()):
            return 2, .004
        if depth >= 2 and depth * 2 >= capacity:
            # Amortize admission while the producer is outrunning the disk.
            return (4, .008) if waiting else (8, .012)
        return (4, .004) if waiting else (8, .004)

    def _traced_loop(self, trace):
        # Propagate diagnostics only, never the opening task's context.
        with _worker_trace(trace):
            self._loop()

    def _drain(self, packets, quantum):
        with self.changed:
            # Never reserve codec scratch for a future, unreceived packet.
            limit = min(packets, len(self.pending), 4, 1 + (64 << 10) // self.slot)
        if not limit:
            return
        log = self.run._log
        scratch = nullcontext()
        if getattr(log, "_claim", None):
            limit = 1
        if limit > 1 and getattr(log, "_compression", None) == "auto":
            # The first codec buffer is already funded. Additional compressed
            # frames can coexist until the atomic head has been published.
            try:
                scratch = self.run._group.reserve(Resources(memory_bytes=(limit-1)*self.slot))
            except ResourceBusy:
                limit = 1

        remaining = packets
        def consume(ctx):
            nonlocal remaining
            if remaining == packets and metrics is not None:
                metrics.queue_ns += perf_counter_ns() - started
            if not remaining:
                return False
            # A protected peer may have appeared during admission. Finish
            # one atomic prefix, then return the slot before starting another.
            if remaining < packets and self.run._group.machine is not None:
                if self.run._group.machine._contention()[2]:
                    return False
            count = self._write_head(min(remaining, limit))
            if metrics is not None:
                metrics.batch_requests += count
            remaining -= count
            return bool(count)

        with scratch, _phase("recording_drain"):
            metrics = _counters()
            started = perf_counter_ns()
            self.run._group.drain_acquisition(
                consume, request=Resources(1), admission_timeout=.05, max_packets=packets,
                quantum=quantum, cancelled=self.stop.is_set)

    def _loop(self):
        while True:
            with self.changed:
                queues = (self, self.upstream)
                trim = not self.has_pending() and any(
                    q and q.depth and (q.capacity > q.depth.floor or q.depth.arrivals) for q in queues)
                timeout = .5 if trim else None
                if not self.changed.wait_for(lambda: self.stop.is_set() or (self.pending and not self.failure),
                                             timeout):
                    if not self.source.locked() and not self.has_pending():
                        for queue in queues:
                            if queue and queue.depth:
                                queue.depth.adjust(queue, idle=True)
                    continue
                if self.stop.is_set():
                    return
            try:
                self._pace()
                if self.stop.is_set():
                    return
                packets, quantum = self._drain_limit()
                self._drain(packets, quantum)
            except ResourceBusy as exc:
                with self.changed:
                    self.waiting = exc.resource
                # The CPU grant is already back in UARM before either wait.
                if exc.resource in ("archive_backlog", "compression_backlog"):
                    self.run._lane.wait_writable(.05)
                else:
                    self.stop.wait(.002)
            except Exception as exc:
                if self.stop.is_set():
                    return
                with self.changed:
                    self.failure = _failure(exc)
                    self.waiting = None
                    self.changed.notify_all()

    def prepare_close(self, discard):
        # Match ResourceScope.close before making a rejected self-close observable.
        _check_shutdown(self.run._group._scope._owners)
        with self.changed:
            if not discard and self.has_pending():
                raise ResourceBusy("ingress")
            self._stop()

    def _stop(self):
        with self.changed:
            self.stop.set()
            self.changed.notify_all()

    def _join(self):
        if self.depth or (self.upstream and self.upstream.depth):
            host = self.run._group._host
            with host._lock:
                host._source_buffers.members.remove(self)
        if self.worker.ident is not None:
            self.worker.join()
        with self.source, self.changed:
            self.pending.clear()
            self.size = 0
            if self.upstream:
                self.upstream.pending.clear()
                self.upstream.size = 0
