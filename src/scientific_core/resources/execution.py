"""Short-lived worker allowances and payload-free diagnostics."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Condition, Event, get_ident
from time import perf_counter, perf_counter_ns, sleep

from .budget import Resources, _EMPTY
from . import _signals
from ..runtime.diagnostics import _counters, _phase
from ..lifecycle import _participating, ScopeClosed
from ..transport.memory import _task_memory
from ..transport.disk import TemporaryDiskBudget, _task_io
from ..transport.limits import TransferBudget

# Local head starts in submissions. The former five classes keep their spacing.
_PRIORITY = {"acquisition": -4, "interactive": 0, "persistence": 4, "foreground": 8,
             "background": 16, "batch": 24, "maintenance": 32}
WORKLOADS = tuple(_PRIORITY)


class OwnerCalls:
    """Track synchronous calls without holding a lifecycle lock across user code."""
    def __init__(self):
        self._stop = Event()
        self._condition = Condition()
        self._active = 0
        self.page = None
        self.release_page = None

    def stop(self):
        self._stop.set()

    def close(self):
        with self._condition:
            self._condition.wait_for(lambda: not self._active)
        self.drop_page()

    def drop_page(self):
        # A sealed stream can retire its subscription before scope shutdown.
        with self._condition:
            page, release = self.page, self.release_page
            self.page = self.release_page = None
        if release is not None:
            release(page)

    @contextmanager
    def tracked(self):
        with self._condition:
            if self._stop.is_set():
                raise ScopeClosed("Resource group closed.")
            self._active += 1
        try:
            with _participating(self):
                yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def invoke(self, admission, work, timeout, cancelled):
        """Use an existing grant. Its owner releases it after collecting the result."""
        from ..runtime.context import ExecutionContext

        def stopped():
            return self._stop.is_set() or (cancelled is not None and cancelled())

        with (_participating(self), _phase("owner_call"),
              _task_memory(admission.group._host.memory, admission.granted.memory_bytes) as memory,
              admission.activate(memory)):
            ctx = ExecutionContext(slots=admission.granted.slots, timeout=timeout, cancelled=stopped)
            return ctx._run(work, ctx)

    def run(self, admission, work, timeout, cancelled, admission_timeout=0.):
        from .budget import ResourceBusy
        with self.tracked():
            deadline = perf_counter() + admission_timeout if admission_timeout else None
            try:
                if deadline is None:
                    if not admission.acquire(admission.request.slots):
                        raise ResourceBusy(admission.reason)
                else:
                    admission.defer_probe = True
                    self._wait(admission, deadline, cancelled)
                    # A stop predicate may itself consume the last part of the deadline.
                    def checked(ctx):
                        from .budget import AdmissionTimeout
                        if perf_counter() >= deadline:
                            raise AdmissionTimeout()
                        return work(ctx)
                    return self.invoke(admission, checked, timeout, cancelled)
                return self.invoke(admission, work, timeout, cancelled)
            finally:
                # A pending turn also holds an OS lease, even without a local grant.
                if admission.start is None:
                    admission.release_machine()
                else:
                    admission.release("exited")

    def _wait(self, admission, deadline, cancelled):
        from .budget import AdmissionTimeout
        urgent = admission.workload in ("acquisition", "interactive", "persistence")
        delay = .0002 if urgent else .00075
        # Coalesce brief background conflicts before publishing a waiter.
        # Critical producers and interactive clients keep their place immediately.
        enqueue = perf_counter() if urgent else perf_counter() + .008
        while True:
            if self._stop.is_set() or (cancelled is not None and cancelled()):
                raise CancelledError("Admission cancelled.")
            if perf_counter() >= deadline:
                raise AdmissionTimeout()
            if admission.acquire(admission.request.slots, wait_turn=perf_counter() >= enqueue):
                if perf_counter() >= deadline:
                    raise AdmissionTimeout()
                return
            # Sleep outside both ledgers. Recheck cancellation between attempts.
            remaining = deadline - perf_counter()
            if remaining > 0:
                with _phase("machine_retry"):
                    # Event.wait can round submillisecond pauses to a full
                    # scheduler tick. Check stop again after this bounded sleep.
                    sleep(min(delay, remaining))
                delay = min(.0008 if urgent else .006, delay * 1.5)


@dataclass(frozen=True, slots=True)
class NativeUsage:
    calls: int
    min_limit: int
    max_limit: int
    peak_threads: int | None
    samples: int
    unobserved: int
    over_limit: int

    def _merge(self, other):
        return NativeUsage(self.calls + other.calls, min(self.min_limit, other.min_limit),
                           max(self.max_limit, other.max_limit),
                           max(self.peak_threads or 0, other.peak_threads or 0) or None,
                           self.samples + other.samples, self.unobserved + other.unobserved,
                           self.over_limit + other.over_limit)


@dataclass(frozen=True, slots=True)
class ResourceReport:
    requested: Resources
    granted: Resources
    released: Resources
    workload: str
    wait_ns: int
    run_ns: int
    peak_memory: int
    peak_disk: int
    received_bytes: int
    blocked_by: str | None
    status: str
    implementation: str | None
    estimate_ms: float | None
    cost_source: str | None
    selection_reason: str | None
    policy_reason: str | None
    slot_limit: int | None
    input_bytes: int = 0
    shared_input: bool = False
    machine_limit: int | None = None
    machine_reason: str | None = None
    start_reason: str | None = None
    start_wait_seconds: float = 0.
    yield_count: int = 0
    yielded_ns: int = 0
    resume_wait_ns: int = 0
    resumed_slots: int | None = None
    native: NativeUsage | None = None


class _StartWindow:
    """Local, non-reserving preference for the first grant of a long CPU stage."""
    def __init__(self, seconds):
        self.seconds = seconds
        self.began = self.stamp = self.plateau = self.reason = None
        self.count = 0
        self.elapsed = 0.

    def waiting(self, state, now, room, target, recovery, probe):
        # A previous attempt can still have lost the machine turn or a local grant.
        self.reason = None
        if self.began is None:
            self.began = now
        self.elapsed = max(0., now - self.began)
        if probe:
            self.reason = "recovery_probe"
        elif room >= target:
            self.reason = "target"
        elif self.elapsed >= self.seconds:
            self.reason = "deadline"
        if self.reason or state["stamp"] is None or state["load"] is None or state["reason"] in (
                "startup", "settling", "recovery", "ac_settling"):
            self.count = 0
            self.plateau = None
        else:
            # Repeated polling of a cached observation does not demonstrate stability.
            key = (room, state["battery"], state["low_power"], state["available"], state["reason"])
            if self.plateau != key:
                self.plateau, self.count = key, 0
            if self.stamp != state["stamp"]:
                self.count += 1
            if self.count >= max(2, recovery):
                self.reason = "settled"
        self.stamp = state["stamp"]
        return self.reason is None


class Admission:
    def __init__(self, group, request, workload, plan, min_slots=None, *, start_wait=0.):
        if type(workload) is not str or workload not in WORKLOADS:
            raise ValueError("Invalid workload class.")
        machine = group._host.machine
        if machine is not None and machine._automatic:
            if plan is not None:
                plan = replace(plan, options=tuple(i for i in plan.options if machine._fits(i.resources)))
                request = plan.options[0].resources
            elif not machine._fits(request, min_slots):
                raise ValueError("Request exceeds the machine CPU or memory ceiling.")
        self.group = group
        self.request = request
        self.workload = workload
        self.defer_probe = workload == "acquisition"
        self.plan = plan
        self.min_slots = min_slots
        if start_wait and plan is not None and any(i.device != "cpu" for i in plan.options):
            raise ValueError("A startup wait requires CPU implementations.")
        self.start_window = _StartWindow(start_wait) if start_wait else None
        self.selected = None
        self.decision = None
        self.queued = perf_counter_ns()
        self.start = None
        self.granted = _EMPTY
        self.held = _EMPTY
        self.wait_gate = None
        self.cpu_state = "running"
        self.yield_count = self.yielded_ns = self.resume_wait_ns = 0
        self.resumed_slots = None
        self.reason = None
        self.run_ns = self.peak_memory = self.peak_disk = self.received = 0
        self._input = None
        self._input_bytes = 0
        self.machine_lease = self.machine_index = self.machine_fd = None
        self.machine_page = self.machine_before = self.machine_watch = None
        self._provisional = None
        self.machine_retry_at = 0.
        self.machine_retries = 0
        self._batch_start = None
        self.machine_limit = self.machine_reason = None
        self.learning = self.trial = None
        self.native = None

    def record_external(self, report):
        usage = NativeUsage(1, report.limit, report.limit, report.peak_threads,
                            report.samples, int(report.samples == 0), int(report.exceeded))
        self.native = self.native._merge(usage) if self.native else usage

    def release_machine(self):
        if self._provisional is not None:
            request, transfer = self._provisional
            self._provisional = None
            host = self.group._host
            with host._lock:
                host._change(None, _EMPTY, source=self.group, previous=request, workload=self.workload)
                self.group._results(transfer)
            self.decision = None
        self.machine_retry_at = 0.
        self.machine_retries = 0
        lease, index, page = self.machine_lease, self.machine_index, self.machine_page
        self.machine_page = self.machine_before = self.machine_watch = None
        self.machine_lease = self.machine_index = self.machine_fd = None
        if lease is not None:
            lease.__exit__(None, None, None)
            _signals.notify(page, index)

    def pin_input(self):
        if self.plan is None or self.plan.input_reservation is None:
            return
        source = self.plan.input_reservation
        available = source._pin_input(self.group)
        self._input = source
        try:
            options = tuple(i for i in self.plan.options if i.resources.memory_bytes <= available)
            if not options:
                raise ValueError("No implementation fits alongside the reserved input.")
            self._input_bytes = source._request.memory_bytes
            self.plan = replace(self.plan, options=options)
            self.request = options[0].resources
        except BaseException:
            self.unpin_input()
            raise

    def unpin_input(self):
        if self._input is not None:
            self._input._unpin_input()
            self._input = None

    def _stage_bypass(self, queue, request):
        """Reserve locally before aging a peer. No host lock over ledger I/O."""
        from .budget import ResourceBusy
        host = self.group._host
        if not host._lock.acquire(blocking=False):
            raise ResourceBusy("machine_busy")
        try:
            transfer = 0
            if queue is not None and queue._retained + request.memory_bytes > self.group.limits.memory_bytes:
                if queue._hold_results:
                    raise ResourceBusy("results")
                # Keep the actual results until the machine transaction commits.
                # The grant covers the bytes borrowed from evictable results.
                transfer = min(queue._retained, max(0, request.memory_bytes - host._capacity(self.group._path)))
                self.group._results(-transfer)
            try:
                self.decision = host._admit_queue(queue, self, request)
            except BaseException:
                self.group._results(transfer)
                raise
            self._provisional = request, transfer
        finally:
            host._lock.release()

    def acquire(self, free, queue=None, result_reserve_bytes=None, *, wait_turn=False):
        from .budget import ResourceBusy
        if (self.workload == "batch" and self._batch_start is None
                and self.group.machine is not None):
            self._batch_start = perf_counter_ns()
        if self.machine_retry_at:
            watch = self.machine_watch
            changed = watch and _signals.changed(self.machine_page, watch[0])
            if not changed and perf_counter() < self.machine_retry_at:
                with _phase("machine_deferred_poll"):
                    return False
            if watch:
                with _phase("machine_release_notice" if changed else "machine_release_timeout"):
                    metrics = _counters()
                    if metrics is not None:
                        metrics.queue_ns += perf_counter_ns() - watch[1]
            self.machine_watch = None
        self.machine_retry_at = 0.
        options = self.plan.options if self.plan else (None,)
        if self.learning:
            options = self.learning.ordered(options)
        for option in options:
            request = option.resources if option else self.request
            host = self.group._host
            if self.learning and (pressure := host._controller.pressure()):
                self.release_machine()
                self.reason = pressure
                return False
            local_room = free
            if self.min_slots is not None or self.start_window is not None:
                # Choose a width without probing by repeated failed reservations.
                # The atomic grant below rechecks all ceilings if another queue won the race.
                with host._lock:
                    cap = host._slot_limit(host._controller.current(), self.workload)
                    available = min(free, *(node.limits.slots - node._used.slots for node in self.group._path))
                    local_room = min(available, cap - host._used.slots)
            if self.min_slots is not None:
                width = min(local_room, request.slots)
                if width < self.min_slots:
                    self.reason = "slots" if available < self.min_slots or cap == host.limits.slots else "policy"
                    continue
                request = replace(request, slots=width)
            if request.slots > free:
                self.reason = "slots"
                continue
            if self.learning and queue._results_block(request.memory_bytes, result_reserve_bytes):
                self.release_machine()
                self.reason = "results"
                continue
            if host.machine is not None:
                try:
                    with _phase("machine_admission"):
                        request = host.machine._claim(self, request, queue is not None or wait_turn, local_room, queue)
                    if self.machine_reason == "memory":
                        host._trim_idle()
                except ResourceBusy as error:
                    if error.resource == "machine_width":
                        self.release_machine()
                    self.reason = error.resource
                    if error.resource == "machine_startup":
                        return False
                    continue
                except (ValueError, OSError, RuntimeError) as error:
                    from .machine import MachineError
                    self.release_machine()
                    if isinstance(error, MachineError):
                        raise
                    raise MachineError(f"Machine admission failed ({type(error).__name__}).") from error
                except BaseException:
                    self.release_machine()
                    raise
            try:
                if self._provisional is not None:
                    _, transfer = self._provisional
                    if transfer:
                        retired = []
                        with host._lock:
                            charged = queue._retained - transfer
                            queue._trim_results(charged, retired)
                            self.group._results(queue._retained - charged)
                    self._provisional = None
                elif queue is not None and queue._retained + request.memory_bytes > self.group.limits.memory_bytes:
                    if queue._hold_results:
                        self.release_machine()
                        self.reason = "results"
                        continue
                    # The next grant cannot coexist with this queue's oldest results.
                    # Transfer only on successful admission. Keep references until unlocked.
                    retired = []
                    with host._lock:
                        self.group._results(-queue._retained)
                        try:
                            self.decision = host._admit_queue(queue, self, request)
                            queue._trim_results(host._capacity(self.group._path), retired)
                        finally:
                            self.group._results(queue._retained)
                else:
                    self.decision = host._admit_queue(queue, self, request)
            except ResourceBusy as error:
                self.release_machine()
                self.reason = error.resource
                continue
            except BaseException:
                self.release_machine()
                raise
            self.selected = option
            self.granted = self.held = request
            self.start = perf_counter_ns()
            if self._batch_start is not None and _counters() is not None:
                with _phase("machine_batch_service"):
                    metrics = _counters()
                    if metrics is not None:
                        metrics.queue_ns += self.start - self._batch_start
                self._batch_start = None
            return True
        return False

    def _local_slots(self, width):
        """Only change CPU under the host lock. Other grant components stay charged."""
        self.group._host._change(self.group, Resources(width), source=self.group,
                                 previous=Resources(self.held.slots), workload=self.workload, returning=self)
        self.held = replace(self.held, slots=width)

    def _park(self, check):
        from .budget import ResourceBusy
        machine = self.group.machine
        if machine is not None:
            while True:
                check()
                try:
                    machine._change_slots(self, 0, 0)
                    break
                except ResourceBusy:
                    sleep(.005)
        with self.group._host._lock:
            self._local_slots(0)
            self.cpu_state = "waiting"
            self.yield_count += 1

    def _resume(self, target, minimum, check):
        from .budget import ResourceBusy
        host, machine = self.group._host, self.group.machine
        # A provisional local grant protects against simultaneous returns on this host.
        # Never hold its lock over sensor reads, shared ledger I/O or cancellation callbacks.
        try:
            while True:
                check()
                with host._cpu_change:
                    host._returns[self] = minimum
                    self.cpu_state = "resuming"
                    decision = host._controller.current()
                    width = min(target, host._slot_limit(decision, self.workload) - host._used.slots,
                                *(g.limits.slots - g._used.slots for g in self.group._path))
                    if width < minimum:
                        host._cpu_change.wait(.025)
                        continue
                    try:
                        self._local_slots(width)
                    except ResourceBusy:
                        host._cpu_change.wait(.025)
                        continue
                if machine is not None:
                    try:
                        width = machine._change_slots(self, width, minimum)
                    except ResourceBusy:
                        width = 0
                    with host._cpu_change:
                        if width != self.held.slots:
                            self._local_slots(width)
                        if not width:
                            host._returns.pop(self)
                    if not width:
                        # Other provisional returns must not wake each other in
                        # a tight retry loop under a shared machine limit.
                        sleep(.025)
                        continue
                self.resumed_slots = width
                self.cpu_state = "running"
                return self.held
        finally:
            with host._cpu_change:
                host._returns.pop(self, None)
                host._cpu_change.notify_all()

    def wait(self, wait, target, minimum, check):
        from .budget import ResourceBusy
        if self.wait_gate is not None and not self.wait_gate.acquire(blocking=False):
            raise ResourceBusy("waiting_tasks")
        try:
            self._park(check)
            began = perf_counter_ns()
            try:
                signalled = wait()
            finally:
                self.yielded_ns += perf_counter_ns() - began
            began = perf_counter_ns()
            try:
                return signalled, self._resume(target, minimum, check)
            finally:
                self.resume_wait_ns += perf_counter_ns() - began
        except BaseException:
            self.cpu_state = "aborted"
            raise
        finally:
            if self.wait_gate is not None:
                self.wait_gate.release()

    def release(self, status):
        self.release_machine()
        if self.start is not None:
            self.group._host._change(None, _EMPTY, source=self.group, previous=self.held,
                                     workload=self.workload)
        self.unpin_input()
        reason = None
        estimate = None
        if self.selected:
            reason = "lowest_cost" if self.selected is self.plan.options[0] else "available_alternative"
            if self.plan.automatic_width:
                if self.selected.cost_source == "cpu_timing":
                    reason = "calibrated_width" if self.selected is self.plan.options[0] else "available_alternative"
                else:
                    reason = "automatic_width"
            else:
                estimate = self.plan.cost(self.selected)
            if self.trial and self.trial.probe:
                reason = "recovery_probe"
        return ResourceReport(
            self.request, self.granted, self.granted, self.workload, (self.start or perf_counter_ns()) - self.queued,
            self.run_ns, self.peak_memory, self.peak_disk, self.received, self.reason, status,
            self.selected.name if self.selected else None, estimate,
            self.selected.cost_source if self.selected else None, reason,
            self.decision.reason if self.decision else None, self.decision.slots if self.decision else None,
            self._input_bytes, bool(self.selected and self.selected.shared_input),
            self.machine_limit, self.machine_reason,
            self.start_window.reason if self.start_window and self.start is not None else None,
            self.start_window.elapsed if self.start_window else 0.,
            self.yield_count, self.yielded_ns, self.resume_wait_ns, self.resumed_slots, self.native)

    @contextmanager
    def activate(self, memory):
        job = TaskIO(self.group._host, self.granted, self.selected, self.workload, self.group.storage_budget)
        job.admission = self
        job.thread = get_ident()
        job.root = None
        token = _task_io.set(job)
        started = perf_counter_ns()
        try:
            yield
        finally:
            job.admission = job.root = None
            _task_io.reset(token)
            self.run_ns = perf_counter_ns() - started
            self.peak_memory = memory.peak
            self.peak_disk = job._disk.usage().peak_reserved if job._disk else 0
            self.received = job.transfers.usage().received_bytes if job.transfers else 0
            stats = _counters()
            if stats is not None:
                stats.granted_slots += self.granted.slots
                stats.granted_bytes += self.granted.memory_bytes
                stats.received_bytes += self.received
            for stream in tuple(job.streams):
                stream.close()


class TaskIO:
    def __init__(self, host, resources, selected, workload, storage_budget):
        self.host = host
        self.storage_budget = storage_budget
        self.workload = workload
        self.resources = resources
        self.selected = selected
        self.streams = set()
        self._disk = None
        self.transfers = None
        if resources.transfers:
            self.transfers = TransferBudget(resources.transfers, resources.transfer_bytes,
                                            disk_budget=self.disk)
            self.transfers._owner = host.transfers

    @property
    def disk(self):
        with self.host._lock:
            if self._disk is None:
                self._disk = TemporaryDiskBudget(self.resources.disk_bytes, max_files=self.resources.files,
                                                 directory=self.host.disk.directory)
            return self._disk
