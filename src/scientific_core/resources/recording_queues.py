"""Fair turns for owner-polled recording schedulers sharing one resource host."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, isfinite
from threading import Condition, Event, RLock, TIMEOUT_MAX

from ..lifecycle import ScopeClosed
from ..runtime.diagnostics import _phase
from .budget import ResourceBusy
from .policy import monotonic


@dataclass(frozen=True, slots=True)
class RecordingUsage:
    recordings: int
    pending_samples: int
    pending_segments: int
    throttled: int
    foreground_waiting: int
    compression_waiting: int
    io_limit: int
    io_slots: int
    active_writes: int
    active_compressions: int
    waiting_writes: int
    peak_io: int


@dataclass(frozen=True, slots=True)
class RecordingWindow:
    """Local estimates from successful source writes. Counts are per channel."""
    ceiling_samples: int
    peak_limit_samples: int
    observations: int
    samples_per_second: float
    write_seconds: float
    stall_seconds: float
    pressure: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class RecordingQueueStatus:
    pending_samples: int
    pending_segments: int
    peak_samples: int
    peak_segments: int
    max_pending_samples: int | None
    max_pending_segments: int | None
    blocked_by: str | None
    refusals: int
    throttled_seconds: float
    foreground_starts: int
    compression_starts: int
    turn_waits: int
    write_waits: int
    write_wait_seconds: float
    write_timeouts: int = 0
    window: RecordingWindow | None = None


class _ArchiveWindow:
    """Control durable lag only. No sample data or per-packet history is retained."""
    def __init__(self, batch, ceiling):
        self.batch = batch
        self.ceiling = ceiling if ceiling is not None else 64*batch
        self.floor = min(4*batch, self.ceiling)
        self.limit = self.peak = self.floor
        self.last = self.since = None
        self.rate = self.write = self.stall = 0.
        self.count = 0
        self.pressure = None
        self.reason = "initial"

    def status(self):
        return RecordingWindow(self.ceiling, self.peak, self.count, self.rate, self.write,
                               self.stall, self.pressure, self.reason)

    def update(self, previous, pending, observation):
        now = monotonic()
        if not pending or pending < previous or not previous:
            self.since = now if pending else None
        if observation is None:
            # Only real archive progress allows shrinkage. A recovered cursor,
            # loss declaration or sink attempt supplies no arrival measurement.
            if pending < previous and pending <= self.limit//4 and self.limit > self.floor:
                self.limit = max(self.floor, self.limit//2) if pending else self.floor
                self.reason = "draining"
            return self.limit

        started, samples, self.pressure = observation[:3]
        if self.last is not None:
            interval = max(1e-6, started-self.last)
            rate = samples/interval
            self.rate = rate if not self.rate or interval >= 1 else .75*self.rate + .25*rate
        self.last = started
        self.count += observation[3] if len(observation) == 4 else 1
        self.write = max(now-started, self.write*.875)
        self.stall = now-self.since if self.since is not None else 0.

        # Cover two recent pauses plus a full packet. When UARM cannot fit
        # a full archive job, give disk-backed input a quarter-second lead.
        horizon = max(self.write, self.stall)*2
        reason = "write_latency" if self.write >= self.stall else "archive_stall"
        if self.pressure in ("memory", "io") and horizon < .25:
            horizon, reason = .25, self.pressure
        target = (1 + ceil(self.rate*horizon/self.batch))*self.batch
        if self.pressure in ("memory", "io"):
            target = max(target, 8*self.batch)
        # The first measurements can be sparse or stale after an idle period.
        if 4*pending >= 3*self.limit and target < 2*self.limit:
            target, reason = 2*self.limit, "backlog"
        if target > self.limit:
            self.limit = min(self.ceiling, target)
            self.peak = max(self.peak, self.limit)
            self.reason = reason if target <= self.ceiling else "ceiling"
        return self.limit


class _WriteAdmission:
    """One deadline for the journal lock and shared writer queue, never for a commit."""
    def __init__(self, timeout, context):
        if timeout is not None and (type(timeout) not in (int, float) or not 0 <= timeout <= TIMEOUT_MAX):
            raise ValueError("Expected a bounded nonnegative write timeout or None.")
        self.immediate = timeout == 0
        self.deadline = monotonic() + timeout if timeout else None
        self.context = context

    def check(self, reason):
        # A stop predicate is host code. Never call it under either lock.
        if self.context is not None:
            self.context.checkpoint()
        if self.deadline is not None and monotonic() >= self.deadline:
            raise ResourceBusy(reason)

    def delay(self, reason):
        left = self.deadline - monotonic() if self.deadline is not None else None
        if self.immediate or (left is not None and left <= 0):
            raise ResourceBusy(reason)
        if self.context is not None:
            left = .01 if left is None else min(.01, left)
        return left

    @contextmanager
    def inspect(self, lock):
        # Wait outside the disk queue. After a sleep, recheck cancellation
        # without owning a journal lock, even if the lock just became free.
        while True:
            self.check("recording_writer")
            if lock.acquire(blocking=False):
                break
            delay = self.delay("recording_writer")
            if lock.acquire(timeout=-1 if delay is None else delay):
                lock.release()
        try:
            yield
        finally:
            lock.release()


class _RecordingQueues:
    """One bounded ticket per recording per class, independent of poll frequency."""
    def __init__(self, io_slots, controller):
        if type(io_slots) is not int or io_slots < 1:
            raise ValueError("Expected a positive recording I/O limit.")
        self.io_limit = io_slots
        self.controller = controller
        self.lock = RLock()
        self.members = set()
        self.foreground = {}
        self.background = {}
        self.dispatching = set()
        self.writers = deque()
        self.writing = self.compressing = self.peak = 0
        self.burst = 0

    @property
    def io_slots(self):
        # A fresh UARM I/O pressure signal narrows future admissions. Never
        # interrupt a publication or leave the host reduced after expiry.
        return 1 if self.controller.pressure() == "io" else self.io_limit

    def _expire(self, now):
        # A stopped event loop must not hold anyone else's next admission.
        for queue in (self.foreground, self.background):
            for lane, last in tuple(queue.items()):
                if now-last >= .25:
                    del queue[lane]

    def _io_available(self):
        return self.writing+self.compressing < self.io_slots

    def wake_writer(self):
        # Wake only the next writer. Producers waiting for archive or
        # compression progress have their own condition on the same lock.
        if self.writers:
            self.writers[0][1].set()

    def _background_ready(self):
        # Account for jobs admitted on CPU but not yet entered by a worker.
        # Only other compressors see these intents. Writers may go first.
        demand = self.compressing + len(self.dispatching)
        limit = self.io_slots
        return (not self.writers and self.writing+demand < limit
                and demand < max(1,limit-1))

    def usage(self):
        with self.lock:
            self._expire(monotonic())
            return RecordingUsage(len(self.members), sum(lane.samples for lane in self.members),
                                  sum(lane.segments for lane in self.members),
                                  sum(bool(lane.blocked) for lane in self.members),
                                  len(self.foreground), len(self.background), self.io_limit, self.io_slots,
                                  self.writing, self.compressing, len(self.writers), self.peak)


class _RecordingLane:
    """Session-only admission state. Committed storage remains the source of truth."""
    def __init__(self, queues, max_samples, max_segments, batch, adaptive=False):
        self.queues = queues
        self._drained = Condition(queues.lock)
        self.window = _ArchiveWindow(batch, max_samples) if adaptive else None
        if self.window:
            max_samples = self.window.limit
        self.max_samples = max_samples
        self.max_segments = max_segments
        self._low = min(max_samples//2, max_samples-batch) if max_samples else 0
        self.samples = self.sealed = self.examined = 0
        self.peak_samples = self.peak_segments = 0
        self.blocked = None
        self._archive_full = self._compression_full = False
        self._since = self._elapsed = 0.
        self.refusals = self.foreground = self.background = self.waits = 0
        self.write_waits = self.write_timeouts = self.write_seconds = 0
        self.commit_seconds = 0.
        with queues.lock:
            queues.members.add(self)

    @property
    def segments(self):
        return max(0, self.sealed-self.examined)

    def close(self):
        q = self.queues
        with q.lock:
            q.members.discard(self)
            q.foreground.pop(self, None)
            q.background.pop(self, None)
            q.dispatching.discard(self)
            for lane, event in q.writers:
                if lane is self:
                    event.set()
            self._drained.notify_all()

    def _refresh(self):
        self.peak_samples = max(self.peak_samples,self.samples)
        self.peak_segments = max(self.peak_segments,self.segments)
        if self.max_samples is not None:
            if self.samples >= self.max_samples:
                self._archive_full = True
            elif self.samples <= self._low:
                self._archive_full = False
        if self.max_segments is not None:
            if self.segments >= self.max_segments:
                self._compression_full = True
            elif self.segments <= self.max_segments//2:
                self._compression_full = False
        blocked = ("archive_backlog" if self._archive_full else
                   "compression_backlog" if self._compression_full else None)
        if blocked and not self.blocked:
            self._since = monotonic()
        elif self.blocked and not blocked:
            self._elapsed += monotonic()-self._since
            self._drained.notify_all()
        self.blocked = blocked

    @staticmethod
    def observe(count, pressure):
        return monotonic(), count, pressure

    def published(self, samples, sealed, observation=None):
        with self.queues.lock:
            if self.window:
                self.max_samples = self.window.update(self.samples, samples, observation)
                self._low = min(self.max_samples//2, self.max_samples-self.window.batch)
            self.samples, self.sealed = samples, sealed
            self._refresh()

    def advanced(self, cursor):
        with self.queues.lock:
            self.examined = cursor
            self._refresh()

    def accept(self, count):
        # Called under the log's writer lock, after checking receipt replays.
        with self.queues.lock:
            if self.max_samples is not None and self.samples+count > self.max_samples:
                # The remaining headroom may be smaller than a whole packet.
                self._archive_full = True
                self._refresh()
            if self.blocked:
                self.refusals += 1
                raise ResourceBusy(self.blocked)

    def wait_writable(self, timeout):
        if type(timeout) not in (int,float) or not 0 <= timeout <= TIMEOUT_MAX or not isfinite(timeout):
            raise ValueError("Expected a bounded nonnegative timeout in seconds.")
        q = self.queues
        with q.lock:
            ready = self._drained.wait_for(lambda: not self.blocked or self not in q.members, timeout)
            if self not in q.members:
                raise ScopeClosed("Recording closed.")
            return ready

    def archive_pressure(self):
        with self.queues.lock:
            # Raising the source limit must not postpone archive catch-up.
            return self._archive_full or (self.window is not None and self.samples >= self.window.floor)

    def status(self):
        with self.queues.lock:
            elapsed = self._elapsed + (monotonic()-self._since if self.blocked else 0)
            return RecordingQueueStatus(self.samples, self.segments, self.peak_samples,
                      self.peak_segments, self.max_samples, self.max_segments, self.blocked,
                      self.refusals, elapsed, self.foreground, self.background, self.waits,
                      self.write_waits, self.write_seconds, self.write_timeouts,
                      self.window.status() if self.window else None)

    def ready(self, background, needed):
        q = self.queues
        with q.lock:
            queue = q.background if background else q.foreground
            if needed:
                queue[self] = monotonic()
            else:
                queue.pop(self,None)

    def turn(self, background):
        # Only the queue head can attempt a grant. No coordinator lock is
        # held across TaskManager calls, IO, the journal lock or a callback.
        q = self.queues
        with q.lock:
            now = monotonic()
            q._expire(now)
            queue = q.background if background else q.foreground
            queue[self] = now
            if background and not q._background_ready():
                return "recording_io"
            # One short slice after eight foreground admissions prevents a
            # continuously runnable peer starving an older confirmed extent.
            maintenance = bool(q.background and q._background_ready()
                               and (not q.foreground or q.burst >= 8))
            if background != maintenance or next(iter(queue)) is not self:
                self.waits += 1
                return "recording_turn"
            if background:
                q.dispatching.add(self)
            return None

    def finish(self, background, started):
        q = self.queues
        with q.lock:
            queue = q.background if background else q.foreground
            queue.pop(self,None)
            if background:
                if not started:
                    q.dispatching.discard(self)
                self.background += int(started)
                q.burst = 0
            elif started:
                self.foreground += 1
                q.burst = min(8,q.burst+1) if q.background else 0

    def competing(self):
        with self.queues.lock:
            return len(self.queues.members) > 1

    def collected(self):
        # A failed dispatch or pre-start cancellation never entered compress().
        with self.queues.lock:
            self.queues.dispatching.discard(self)

    @contextmanager
    def admission(self, timeout, context):
        try:
            yield _WriteAdmission(timeout, context)
        except ResourceBusy as error:
            if timeout is not None and error.resource in ("recording_io", "recording_writer"):
                with self.queues.lock:
                    self.write_timeouts += 1
            raise

    def _enter_writer(self, admission):
        q = self.queues
        with q.lock:
            if self not in q.members:
                raise ScopeClosed("Recording closed.")
            if not q.writers and q._io_available():
                q.writing += 1
                q.peak = max(q.peak, q.writing + q.compressing)
                return
            if admission is not None and admission.immediate:
                raise ResourceBusy("recording_io")
            start = monotonic()
            self.write_waits += 1
            # A source submission and an archive acknowledgement can be
            # waiting concurrently on the same lane. Give each its own turn.
            ready = Event()
            ticket = (self, ready)
            q.writers.append(ticket)
            reduced = q.writers[0] is ticket and q.io_slots < q.io_limit
        try:
            while True:
                delay = admission.delay("recording_io") if admission else None
                # Pressure can also expire without a new sample. Only the
                # head needs to watch for the return of a throttled slot.
                if reduced:
                    delay = .1 if delay is None else min(delay, .1)
                ready.wait(delay)
                if admission is not None:
                    admission.check("recording_io")
                with q.lock:
                    if self not in q.members:
                        raise ScopeClosed("Recording closed.")
                    if q.writers[0] is ticket and q._io_available():
                        q.writing += 1
                        q.peak = max(q.peak, q.writing + q.compressing)
                        return
                    reduced = q.writers[0] is ticket and q.io_slots < q.io_limit
                    ready.clear()
        finally:
            with q.lock:
                q.writers.remove(ticket)
                self.write_seconds += monotonic()-start
                q.wake_writer()

    @contextmanager
    def write(self, admission=None):
        q = self.queues
        with _phase("recording_io_admission"):
            self._enter_writer(admission)
        try:
            start = monotonic()
            yield
            elapsed = monotonic() - start
            self.commit_seconds = (.75*self.commit_seconds + .25*elapsed
                                   if self.commit_seconds else elapsed)
        finally:
            with q.lock:
                q.writing -= 1
                q.wake_writer()

    def yield_io(self):
        with self.queues.lock:
            return bool(self.queues.writers)

    @contextmanager
    def compress(self):
        q = self.queues
        with q.lock:
            q.dispatching.discard(self)
            if not q._background_ready():
                raise ResourceBusy("recording_io")
            q.compressing += 1
            q.peak = max(q.peak,q.writing+q.compressing)
        try:
            yield
        finally:
            with q.lock:
                q.compressing -= 1
                q.wake_writer()
