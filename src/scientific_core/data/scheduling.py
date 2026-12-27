"""One owner-driven scheduler for a protected live FIFO. No independent worker pool."""
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
from threading import get_ident
from time import monotonic
from types import MappingProxyType

from ..lifecycle import ScopeClosed
from ..resources import FrameTiming, ResourceBusy, ResourceReport, Resources
from ..resources.budget import _validate
from ..tasks import Status
from .chains import StreamChain
from .fifo import StreamStats


@dataclass(frozen=True, slots=True)
class StreamCompletion:
    """One completed operation. Only plots can be provisional or superseded."""
    role: str
    ticket: int
    first: int | None
    stop: int | None
    value: object
    error: str | None
    preview: bool
    report: ResourceReport


@dataclass(frozen=True, slots=True)
class StreamLoad:
    """Owner snapshot. Positions are exclusive absolute sample IDs per channel."""
    stream: StreamStats
    accepted: int
    pending_packets: int
    ingress_bytes: int
    catch_up: bool
    pressure: str | None
    slot_limit: int
    active: MappingProxyType
    waiting: MappingProxyType
    paused: tuple
    superseded: int
    idle: bool


@dataclass(frozen=True, slots=True)
class _Request:
    ticket: int
    work: object
    resources: Resources
    minimum: int = 1
    refine: bool = False
    local_stop: int | None = None


@dataclass(frozen=True, slots=True)
class _Job:
    name: str
    request: _Request
    slots: int
    preview: bool


@dataclass(frozen=True, slots=True)
class _Output:
    first: int
    stop: int
    value: object = None


class StreamScheduler:
    """Drive from one owner thread. The group owns all grants, tasks and shutdown."""

    def __init__(self, ring, token, commit, pending_packets, archive_samples, archive_request,
                 high_water, low_water, frame_ms):
        if token is not ring._token or not ring._archive or not ring._history:
            raise ValueError("A protected FIFO with retained pages is required.")
        if not callable(commit):
            raise TypeError("Expected a durable archive sink.")
        if (type(pending_packets) is not int or pending_packets < 1
                or any(type(x) not in (int,float) for x in (high_water, low_water))
                or not 0 <= low_water < high_water <= 1):
            raise ValueError("Invalid packet bound or archive watermarks.")
        ring._group.frame_budget_ms(frame_ms)
        self._frame_ms = frame_ms
        self._ring, self._commit = ring, commit
        self._owner = get_ident()
        self._limit = pending_packets
        self._batch = ring._archive_limit(archive_samples)
        self._per_sample = ring.archive_working_bytes(1)
        self._archive = archive_request
        self._low, self._high = low_water, high_water
        self._host = ring._group._host
        self._accepted = ring._stop
        self._packets = deque()
        self._pending = {}
        self._running = {}
        self._paused = set()
        self._waiting = {}
        self._age = dict.fromkeys(("ingest", "plot", "archive", "compute"), 0)
        self._serial = self._ticket = self._plot_ticket = self._superseded = 0
        self._slow_until = 0
        self._catch_up = False
        self._pressure = None
        self._closed = False
        self._compression = None
        self._lane = None
        self._local_log = None
        self._archive_deadline = None
        self._ingress = ring.archive_working_bytes()//2 * pending_packets
        _validate(archive_request, ring._group.limits)
        if archive_request.slots != 1:
            raise ValueError("The ordered archive requires one slot.")
        retry = (ring._archive_end or ring._archived)-ring._archived
        if retry > self._batch:
            raise ValueError("Archive limit cannot fit the unconfirmed packet.")
        self._base = ring._request
        self._include_fixed(Resources(memory_bytes=self._ingress))
        self._group = ring._group.child()
        try:
            self._group.reserve(Resources(memory_bytes=self._ingress))
            self._queue = self._group.queue(max_outstanding=5, max_results=5)
            self._group._scope.defer(self._release)
        except BaseException:
            self._group.close()
            raise

    def _include_fixed(self, resources):
        # Reject permanent deadlocks before taking ownership. The archive can
        # shrink to a single sample, except when replaying an uncertain commit.
        self._base = self._base._change(resources, 1)
        ring = self._ring
        retry = (ring._archive_end or ring._archived)-ring._archived
        self._check_fit(replace(self._archive, memory_bytes=self._archive.memory_bytes
                                + max(1,retry)*self._per_sample))

    def _check_fit(self, resources):
        _validate(self._base._change(resources, 1), self._ring._group.limits)

    def _open(self):
        if self._closed or self._group._stopped:
            raise ScopeClosed("Stream scheduler closed.")
        if get_ident() != self._owner:
            raise RuntimeError("Drive this scheduler from its owner thread.")
        self._queue._allow_mutation()

    def offer(self, channels, *, first, breaks=()):
        """Copy an ordered packet into a bounded mailbox. Return the accepted stop."""
        self._open()
        if type(first) is not int:
            raise ValueError("An absolute start is required.")
        ring = self._ring
        ring._position(first, self._accepted)
        if len(self._packets) == self._limit:
            raise ResourceBusy("ingress")
        data, end = ring._packet(channels, first, breaks)
        if len(breaks) > end-first:
            raise ValueError("Too many break offsets.")
        self._packets.append((first, end, dict(zip(ring._names, data)), breaks))
        self._accepted = end
        return end

    def _enqueue_record(self, first, stop, load):
        """One verified journal interval. Fetch payload only in the admitted worker."""
        self._open()
        self._ring._position(first, self._accepted)
        if self._packets:
            raise ResourceBusy("ingress")
        self._packets.append((first, stop, load, None))
        self._accepted = stop

    def request_plot(self, viewport, *, channels=None, memory_bytes=0, max_points=1_000_000):
        """Replace obsolete navigation. During overload return an M4 preview before refinement."""
        from ..ui_model.plots import PlotViewport
        self._open()
        if type(viewport) is not PlotViewport or type(max_points) is not int or max_points < 1:
            raise ValueError("Expected a viewport and a positive point bound.")
        if channels is not None:
            channels = tuple(channels)
            if (not channels or any(type(k) is not str or k not in self._ring._names for k in channels)
                    or len(set(channels)) != len(channels)):
                raise ValueError("Invalid plot channels.")
        request = Resources(1, memory_bytes)
        self._check_fit(request)
        self._ticket += 1
        self._plot_ticket = self._ticket
        if "plot" in self._pending:
            self._superseded += 1
        elif "plot" in self._running:
            self._superseded += 1
            job = self._running["plot"]
            if self._queue.get(job.name).status is Status.RUNNING:
                self._queue.cancel(job.name)
        self._pending["plot"] = _Request(self._ticket, (viewport, channels, max_points), request)
        return self._ticket

    def request_compute(self, work, *, request=None, min_slots=1):
        """Run this ring's chain or work(ctx, view) exactly once on an admitted snapshot."""
        self._open()
        chain = type(work) is StreamChain
        if (chain and work._ring is not self._ring) or (not chain and not callable(work)):
            raise ValueError("Expected a local chain or a snapshot operator.")
        if "compute" in self._pending or "compute" in self._running:
            raise ResourceBusy("compute")
        minimum = work.working_bytes() if chain else 0
        if request is None:
            request = Resources(1, minimum)
        _validate(request, self._group.limits)
        if (type(min_slots) is not int or not 1 <= min_slots <= request.slots
                or request.memory_bytes < minimum or min_slots > self._host._width("background")):
            raise ValueError("Invalid computation width or insufficient chain scratch.")
        self._check_fit(replace(request, slots=min_slots))
        self._ticket += 1
        self._pending["compute"] = _Request(self._ticket, work, request, min_slots)
        return self._ticket

    def retry(self, role):
        """Resume a failed stream role with the original absolute interval."""
        self._open()
        if role not in self._paused:
            raise ValueError("This role has no failed operation.")
        self._paused.remove(role)

    def cancel(self, ticket):
        """Withdraw a plot or computation. An active worker releases its grant on actual exit."""
        self._open()
        if type(ticket) is not int or ticket < 1:
            raise ValueError("Expected a positive request ticket.")
        for role in ("plot", "compute"):
            pending = self._pending.get(role)
            if pending is not None and pending.ticket == ticket:
                del self._pending[role]
                self._age[role] = 0
                return True
            active = self._running.get(role)
            if (active is not None and active.request.ticket == ticket
                    and self._queue.get(active.name).status is Status.RUNNING):
                self._queue.cancel(active.name)
                return True
        return False

    def usage(self):
        """Read queue state and last admission decisions without running work."""
        self._open()
        stats = self._ring.usage()
        active = {role:job.slots for role,job in self._running.items()}
        idle = not (self._running or self._pending or self._packets or stats.archive_backlog or self._paused)
        return StreamLoad(stats, self._accepted, len(self._packets), self._ingress, self._catch_up,
                          self._pressure, min(self._host.usage().slot_limit, self._group.limits.slots),
                          MappingProxyType(active),
                          MappingProxyType(dict(self._waiting)), tuple(sorted(self._paused)),
                          self._superseded, idle)

    def _foreground_idle(self):
        """A replaceable physical representation cannot change source coverage."""
        return not (self._pending or self._packets or self._running.keys()-{"compress"}
                    or self._paused-{"compress"})

    def _feedback(self, stats, timing, completed):
        host = self._host
        budget = self._group.frame_budget_ms(self._frame_ms)
        # Use the local preparation time when the renderer has no feedback.
        # Neither path adds display synchronization to CPU work.
        cost = (max(timing.cpu_ms, timing.gpu_ms or 0) if timing is not None else
                max((r.report.run_ns/1e6 for r in completed if r.role == "plot" and not r.error),
                    default=0))
        if cost > budget:
            self._slow_until = monotonic() + .25
        current = host.usage()
        self._pressure = self._group.pressure
        if not self._pressure and current.reason in ("gc", "latency", "throughput"):
            self._pressure = current.reason
        if not self._pressure and monotonic() < self._slow_until:
            self._pressure = "frame"
        with host._lock:
            if not self._pressure and host._interactions:
                self._pressure = "interaction"
        if not self._pressure and len(self._packets) == self._limit:
            self._pressure = "ingress"
        ratio = stats.archive_backlog / self._ring._capacity
        if ratio >= self._high or (stats.archive_backlog and self._lane is not None
                                   and self._lane.archive_pressure()):
            self._catch_up = True
        elif ratio <= self._low:
            self._catch_up = False
        if self._packets and self._packets[0][1] > stats.archived + self._ring._capacity:
            self._catch_up = True
        return min(current.slot_limit, self._group.limits.slots)

    def _collect(self):
        queue = self._queue
        job = self._running.get("compress")
        if job is not None and self._compression.retained is not None:
            # Transfer staged bytes from the finished worker's grant to a
            # disk-only hold before another group can claim the freed space.
            with self._host._locked(True, False):
                queue.poll()
                if queue.get(job.name).status not in (Status.RUNNING, Status.CANCELLING):
                    size = self._compression.log._resume_size
                    self._compression.retained.resize(Resources(disk_bytes=size))
        else:
            queue.poll()
        completed = []
        for role, job in tuple(self._running.items()):
            task = queue.get(job.name)
            if task.status in (Status.RUNNING, Status.CANCELLING):
                continue
            del self._running[role]
            if role == "compress":
                self._lane.collected()
            report = queue.resource_report(job.name)
            result = queue._retire_private(job.name)
            if role == "plot" and (role in self._pending or job.request.ticket != self._plot_ticket):
                continue
            if type(result) is str:
                if role == "compress" and result == "slice":
                    continue
                self._waiting[role] = result
                if role == "compress":
                    self._compression.defer(result)
                if role in ("plot", "compute"):
                    self._pending.setdefault(role, job.request)
                continue
            error = None
            if task.status is not Status.SUCCEEDED:
                error = task.error or task.status.value
                if role == "compress":
                    self._compression.work = None
                if role in ("archive", "ingest", "compress"):
                    self._paused.add(role)
            elif role == "ingest":
                self._packets.popleft()
            elif role == "compress":
                self._compression.complete(result.value)
            elif role == "plot" and job.preview:
                self._pending[role] = replace(job.request, refine=True)
            completed.append(StreamCompletion(role, job.request.ticket,
                             result.first if result else None, result.stop if result else None,
                             result.value if result else None, error, job.preview, report))
        return completed

    def _available(self):
        with self._host._lock:
            return self._host._capacity(self._group._path)

    def _archive_working_bytes(self):
        return self._archive.memory_bytes + self._batch * self._per_sample

    def _archive_signal(self):
        # A producer must not wait behind memory reclamation for an optional
        # estimate. Admission of the actual job still uses the normal ledger.
        if self._host._lock.acquire(blocking=False):
            try:
                if self._host._capacity(self._group._path) < self._archive_working_bytes():
                    return "memory"
            finally:
                self._host._lock.release()
        return self._group.pressure

    def _archive_width(self):
        if self._local_log is None:
            return 1
        return self._group.machine._archive_width(self._lane.commit_seconds)

    def _pack_archive(self, stats, order, completed):
        # Give already journalled input a turn before publishing the local
        # frontier. Never wait for the producer, a reader or a failed job.
        if (self._local_log is None or "archive" not in order or self._catch_up
                or "ingest" in self._paused or "ingest" in self._waiting
                or self._lane.blocked):
            return
        width = self._archive_width()
        if width == 1 or stats.archive_backlog >= self._batch*width:
            return
        # The owner feeds one interval before collecting the previous job.
        # Allow one poll to discover a following interval (possibly a gap).
        more = ("ingest" in order or "ingest" in self._running or
                (self._accepted < self._local_log.state.registered
                 and any(event.role == "ingest" for event in completed)))
        if more:
            now = monotonic()
            if self._archive_deadline is None:
                self._archive_deadline = now + .032
            if now < self._archive_deadline:
                order.remove("archive")

    def _archive_job(self, stats):
        available = self._available() - self._archive.memory_bytes
        size = min(self._batch, stats.archive_backlog, available//self._per_sample)
        with self._ring._lock:
            retry = (self._ring._archive_end or stats.archived)-stats.archived
        if size < max(1, retry):
            # Plan against whole spare slots only when ordinary headroom cannot
            # make progress. No release before the CPU, I/O turn and actual grant.
            with self._host._lock:
                available = self._host._critical_capacity(self._group._path) - self._archive.memory_bytes
            size = min(self._batch, stats.archive_backlog, available//self._per_sample)
        if size < max(1, retry):
            self._waiting["archive"] = "memory_bytes"
            return None
        size = retry or size
        grant = replace(self._archive, memory_bytes=self._archive.memory_bytes + size*self._per_sample)
        # Snapshot the verified extent, not the policy. A freshly reopened
        # owner may only learn of a competing writer during this admission.
        stop = stats.stop if not retry and self._local_log is not None else None
        return _Request(stats.archived, size, grant, local_stop=stop)

    def _execute(self, ctx, role, job, preview):
        ring = self._ring
        ctx.checkpoint()
        if role == "compress":
            result = self._compression.execute(ctx, job.work)
            if type(result) is str:
                return result
            return _Output(job.work.prior.stop, job.work.end.stop, result)
        if role == "ingest":
            first, end, data, breaks = job.work
            if breaks is None:
                data, breaks = data(first, end)
            try:
                ring._write(self, data, first, breaks)
            except ResourceBusy as busy:
                return busy.resource
            return _Output(first, end)
        if role == "archive":
            prefix = None
            if job.local_stop is not None and job.local_stop > job.ticket + job.work:
                stop = min(job.local_stop, job.ticket + job.work*self._archive_width())
                if stop > job.ticket + job.work:
                    prefix = (stop, self._local_log.confirm_prefix)
            stop = ring._drain(self, self._commit, job.work, 1, local_prefix=prefix)
            return _Output(job.ticket, stop)
        if role == "compute" and type(job.work) is StreamChain:
            result = job.work.run()
            return _Output(result.first, result.stop, result)
        with ExitStack() as held:
            try:
                view = held.enter_context(ring.acquire())
            except ResourceBusy as busy:
                return busy.resource
            if role == "plot":
                from ..ui_model.plots import PlotModel
                viewport, channels, limit = job.work
                model = PlotModel(view.series, aggregation="m4", align_motion=True, motion_stride=4)
                value = model.frame(viewport, channels=channels, moving=preview, max_points=limit)
            else:
                value = job.work(ctx, view)
            return _Output(view.first, view.stop, value)

    def _start(self, role, job, preview, width):
        # Admission is atomic in TaskManager. Never leave a speculative job in
        # its ready heap with an obsolete priority or a stale memory allowance.
        queue = self._queue
        background = role == "compress"
        lane = self._lane
        if lane is not None:
            reason = lane.turn(background)
            if reason:
                self._waiting[role] = reason
                return False
        self._serial += 1
        name = f"stream-{self._serial}"
        workload = {"plot":"interactive", "archive":"persistence", "ingest":"acquisition",
                    "compute":"background", "compress":"background"}[role]
        request = replace(job.resources, slots=width)
        slots = 0
        try:
            slots, reason = queue._try_managed(name, lambda ctx:self._execute(ctx, role, job, preview),
                                               request, workload, job.minimum)
        finally:
            if lane is not None:
                lane.finish(background, bool(slots))
        if reason:
            self._waiting[role] = reason
            return False
        self._running[role] = _Job(name, self._pending.get(role, job), slots, preview)
        self._pending.pop(role, None)
        return True

    def _plan(self, stats, limit):
        ring = self._ring
        ready = set(self._pending)
        if self._packets:
            ready.add("ingest")
        if stats.archive_backlog:
            ready.add("archive")
        ready.difference_update(self._running)
        ready.difference_update(self._paused)
        with ring._lock:
            history = ring._history
            if "ingest" in ready:
                first, end, _, _ = self._packets[0]
                pages = range(first//ring._size, (end-1)//ring._size + 1)
                if end > stats.archived + ring._capacity:
                    self._waiting["ingest"] = "archive"
                elif not history.can_replace(pages):
                    self._waiting["ingest"] = "retained_pages"
            for role in ready.intersection(("plot","compute")):
                if stats.first == stats.stop:
                    self._waiting[role] = "empty"
                elif self._waiting.get("ingest") == "retained_pages":
                    self._waiting[role] = "retained_pages"
                elif ring._stop not in history.versions and len(history.versions) == history.limit:
                    self._waiting[role] = "generations"
        ready.difference_update(self._waiting)

        def rank(role):
            if role == "archive" and self._catch_up:
                return 0, 0
            if role == "ingest" and limit > 1 and not self._catch_up:
                return 1, 0
            return 2, -self._age[role]
        return sorted((r for r in self._age if r in ready), key=rank)

    def _free_slots(self):
        host = self._host
        with host._lock:
            return min(host._controller.current().slots - host._used.slots,
                       *(node.limits.slots - node._used.slots for node in self._group._path))

    def _host_full(self):
        # A saturated child group must not reserve a turn on a different
        # branch that can still use the host's spare CPUs.
        with self._host._lock:
            return self._host._used.slots >= self._host._controller.current().slots

    def _compression_request(self, stats, limit):
        compression = self._compression
        if compression is None or "compress" in self._paused:
            return
        log = compression.log
        busy = bool(self._packets or stats.archive_backlog or self._pending
                    or self._accepted < log.state.registered or compression.producer.locked()
                    or self._running.keys()-{"compress"})
        # A full one-packet mailbox is normal during acquisition. Pressure
        # from the device, display or policy still suspends maintenance.
        reason = None if self._pressure == "ingress" else self._pressure
        if compression.paused:
            reason = "paused"
        elif "archive" in self._paused or "ingest" in self._paused:
            reason = "archive"
        elif self._catch_up and "archive" not in self._running:
            reason = "archive"
        # A preview already satisfied the display request. Its refinement
        # waits for pressure to subside and cannot use this spare slot yet.
        elif (any(self._waiting.get(role) != "refinement" for role in self._pending)
              or "archive" in self._waiting and "archive" not in self._running):
            reason = "foreground"
        if "compress" in self._running:
            if reason or busy and not self._running["compress"].request.work.concurrent:
                compression.interrupt.set()
            return
        if compression.cursor >= len(log._sealed):
            return
        if not reason and busy and limit == 1:
            reason = "slots"
        if reason:
            self._waiting["compress"] = reason
            return
        plan = compression.plan(busy or self._lane.competing())
        if plan is None:
            return
        if type(plan) is str:
            self._waiting["compress"] = plan
            return
        reason = self._base._change(plan.resources, 1).exceeds(self._group.limits)
        if not reason and compression.retained is not None and plan.growth:
            # A paused prefix may outlive this job. It must leave the
            # configured temporary disk allowance for the next delivery.
            if self._base.disk_bytes + plan.end.length + self._archive.disk_bytes > self._group.limits.disk_bytes:
                reason = "disk_bytes"
        if not reason and busy and "archive" not in self._running:
            # Leave space for the next ordered delivery even on a small host.
            if self._available() < (plan.resources.memory_bytes + self._per_sample
                                    + self._archive.memory_bytes):
                reason = "memory_bytes"
            elif self._base.files + plan.resources.files + self._archive.files > self._group.limits.files:
                reason = "files"
        if reason:
            self._waiting["compress"] = reason
            return
        return plan

    def _service_compression(self, stats, limit):
        """Record demand even when the previous owner still holds the last slot."""
        if self._compression is None:
            return
        plan = self._compression_request(stats, limit)
        self._lane.ready(True, plan is not None)
        if plan is None:
            return
        if self._free_slots() < 1:
            if not self._host_full():
                self._lane.ready(True, False)
            self._waiting["compress"] = "slots"
            return
        self._compression.interrupt.clear()
        self._start("compress", _Request(plan.number, plan, plan.resources), False, 1)

    def poll(self, *, timing=None):
        """Collect detached replies and admit at most one job per role. Never join a worker."""
        self._open()
        if timing is not None and type(timing) is not FrameTiming:
            raise TypeError("Expected FrameTiming.")
        self._waiting.clear()
        completed = self._collect()
        # A pressure hold prevents the very admission that normally refreshes
        # the signal. Recheck while sealed work is waiting, even on an idle host.
        compression, machine = self._compression, self._group.machine
        if (compression is not None and not self._running and not compression.paused
                and compression.cursor < len(compression.log._sealed)
                and machine is not None and machine._pressure()):
            machine._poll_active()
        stats = self._ring.usage()
        limit = self._feedback(stats, timing, completed)
        for role in self._paused:
            self._waiting[role] = "failed"
        order = self._plan(stats, limit)
        self._pack_archive(stats, order, completed)
        if self._lane is not None:
            self._lane.ready(False, bool(order))
        if not self._pressure and order and len(order) > self._free_slots():
            self._pressure = "slots"
        constrained = bool(self._pressure or self._catch_up)
        for role in order:
            free = self._free_slots()
            if free <= 0:
                self._waiting[role] = "slots"
                continue
            preview = False
            if role == "archive":
                job = self._archive_job(stats)
                if job is None:
                    continue
            elif role == "ingest":
                packet = self._packets[0]
                job = _Request(packet[0], packet, Resources(1))
            else:
                job = self._pending[role]
                if role == "plot":
                    if job.refine and constrained:
                        self._waiting[role] = "refinement"
                        continue
                    preview = constrained
                    # The verified boundary cache is optional even for an exact frame.
                    room = self._available()
                    if "archive" in order and "archive" not in self._running:
                        room -= self._per_sample + self._archive.memory_bytes
                    scratch = min(job.resources.memory_bytes, max(0, room))
                    if scratch != job.resources.memory_bytes:
                        job = replace(job, resources=Resources(1, scratch))
                if role == "compute" and self._catch_up and "archive" not in self._paused:
                    if "archive" not in self._running or free <= job.minimum:
                        self._waiting[role] = "archive"
                        continue
            width = job.resources.slots
            if role == "compute":
                if free < job.minimum:
                    self._waiting[role] = "slots"
                    continue
                # Keep one admission available to the producer on multi-slot hosts.
                width = min(width, max(job.minimum, 1 if constrained else free-1))
            if self._start(role, job, preview, width):
                if role == "archive":
                    self._archive_deadline = None
                self._age[role] = 0
                for other in set(order) - self._running.keys():
                    self._age[other] = min(8, self._age[other]+1)
        if self._lane is not None:
            # Only runnable work can keep a place between polls. A blocked
            # reader, a failed sink or an oversized job must not hold a peer.
            waiting = any(self._waiting.get(r) == "recording_turn" or
                          (self._waiting.get(r) == "slots" and self._host_full()
                           and (r != "compute" or self._pending[r].minimum <= limit))
                          for r in order)
            self._lane.ready(False, waiting)
        self._service_compression(stats, limit)
        return tuple(completed)

    def _release(self):
        self._closed = True
        self._pending.clear()
        self._packets.clear()
        self._running.clear()
        self._commit = None
        self._local_log = None
        self._compression = None
        with self._ring._lock:
            self._ring._scheduler = None

    def close(self, *, discard_pending=False):
        """Drain first. Explicit discard abandons queued work and waits for active calls to exit."""
        if self._closed:
            return
        self._open()
        if type(discard_pending) is not bool:
            raise TypeError("Expected a boolean discard policy.")
        if not discard_pending and not self.usage().idle:
            raise ResourceBusy("stream_pending")
        self._group.close()
