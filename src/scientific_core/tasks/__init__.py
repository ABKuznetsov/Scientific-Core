"""Single-writer task lifecycle, with explicit dependency and cancellation checks."""

from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from contextvars import Context, copy_context
from dataclasses import dataclass, replace
from enum import Enum
from heapq import heappop, heappush
from collections import OrderedDict
from threading import BoundedSemaphore, Event, Lock

from ..project import ProjectChange, _inline_bytes
from ..revisions import Snapshot
from ..identity.keys import _check_identifier
from ..lifecycle import _check_shutdown, _participating
from ..transport.memory import MemoryBudget, MemoryUsage, _task_memory
from ..transport.disk import _task_io
from ..runtime.diagnostics import _queued_trace, _worker_trace, _counters


class Status(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    dependencies: tuple[str, ...]
    status: Status = Status.PENDING
    progress: float = 0
    error: str = ""
    admission_error: str | None = None


@dataclass(slots=True)
class _Job:
    work: Callable
    timeout: float | None
    slots: int
    memory_bytes: int
    order: int
    remaining: int
    trace: object
    admission: object = None
    result_reserve_bytes: int | None = None


@dataclass(slots=True)
class _Running:
    future: Future
    stop: Event
    slots: int
    memory_bytes: int
    admission: object = None
    result_reserve_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class TaskResources:
    """Local queue allocations and a snapshot of the optional shared budget."""
    max_active: int
    max_outstanding: int | None
    active_tasks: int
    pending_tasks: int
    active_slots: int
    reserved_bytes: int
    memory: MemoryUsage | None
    blocked_task: str | None
    blocked_by: str | None
    retained_results: int
    retained_bytes: int
    pending_progress: int
    reserved_result_bytes: int = 0
    waiting_tasks: int = 0
    resuming_tasks: int = 0
    reserved_disk_bytes: int = 0
    reserved_files: int = 0


def _check_task(task_id, dependencies, known):
    _check_identifier(task_id, "Task ID")
    if task_id in known or len(set(dependencies)) != len(dependencies):
        raise ValueError("Duplicate task or dependency.")
    for dependency in dependencies:
        if dependency not in known:
            raise KeyError(dependency)


class TaskManager:
    def __init__(self, max_active=1, *, memory_budget=None, max_outstanding=None,
                 max_results=None, result_bytes=None, result_size=None, resource_group=None,
                 result_policy="evict"):
        if resource_group is not None:
            from ..resources import ResourceGroup
            if (type(resource_group) is not ResourceGroup or memory_budget is not None or
                    max_active > resource_group.limits.slots):
                raise ValueError("Invalid resource group or conflicting limits.")
            memory_budget = resource_group._host.memory
        self._group = resource_group
        self._lifetime = None
        self._reports = OrderedDict()
        self._report_limit = 256
        self._sequence = 0
        if type(max_active) is not int or max_active < 1:
            raise ValueError("Expected a positive worker limit.")
        if memory_budget is not None and not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Expected MemoryBudget.")
        if max_outstanding is not None and (type(max_outstanding) is not int or max_outstanding < 1):
            raise ValueError("Expected a positive outstanding job limit.")
        self.max_active = max_active
        # A parked worker still owns a stack. The pool grows lazily and always
        # keeps room for admitted work, even on a single-slot host.
        extra = min(32, max(4, max_active)) if resource_group is not None else 0
        self._pool_limit = max_active + extra
        self._wait_gate = BoundedSemaphore(extra) if extra else None
        if any(n is not None and (type(n) is not int or n < 0) for n in (max_results, result_bytes)):
            raise ValueError("Invalid completed result budget.")
        if result_size is not None and not callable(result_size):
            raise TypeError("Expected a result size function.")
        if result_policy not in ("hold", "evict"):
            raise ValueError("Expected a hold or evict result policy.")
        self._hold_results = result_policy == "hold" and max_results != 0
        self._max_results, self._result_bytes = max_results, result_bytes
        self._result_size = result_size
        self._measuring = False
        self._retained = 0
        self._budget = memory_budget
        self._max_outstanding = max_outstanding
        self._tasks = {}
        self._jobs = {}
        self._waiting = {}  # Unresolved prerequisite -> submitted jobs only.
        self._changed = set()
        self._ready = []  # Order of submission, independent of order of completion.
        self._machine_waiter = None
        self._learning = None
        self._active = {}
        self._results = OrderedDict()
        self._progress = {}
        self._previews = {}
        self._preview_lock = Lock()
        self._pool = None
        self._closed = False

    def _allow_mutation(self):
        if self._group is not None and _task_io.get() is not None:
            raise RuntimeError("Managed workers cannot drive an owner queue.")
        if self._measuring:
            raise RuntimeError("Cannot modify the task manager from its result_size callback.")

    def add(self, task_id, dependencies=()):
        self._allow_mutation()
        if self._closed:
            raise ValueError("Task manager is closed.")
        dependencies = tuple(dependencies)
        _check_task(task_id, dependencies, self._tasks)
        task = Task(task_id, dependencies)
        self._tasks[task_id] = task
        # A private stream can retire old tasks while later jobs are still waiting.
        self._sequence += 1
        return task

    def get(self, task_id):
        return self._tasks[task_id]

    def _update(self, task_id, **changes):
        self._allow_mutation()
        task = replace(self.get(task_id), **changes)
        self._tasks[task_id] = task
        return task

    def start(self, task_id):
        if self._closed:
            raise ValueError("Task manager is closed.")
        task = self.get(task_id)
        if task.status != Status.PENDING or any(self.get(d).status != Status.SUCCEEDED for d in task.dependencies):
            raise ValueError("Task is not ready.")
        return self._update(task_id, status=Status.RUNNING)

    def report(self, task_id, progress):
        task = self.get(task_id)
        if task.status != Status.RUNNING or not task.progress <= progress <= 1:
            raise ValueError("Invalid task progress.")
        return self._update(task_id, progress=progress)

    def preview(self, task_id):
        """Latest transient observation, available to the owner while running."""
        self.get(task_id)
        with self._preview_lock:
            return self._previews.get(task_id)

    def report_preview(self, task_id, snapshot):
        if type(snapshot) is not Snapshot:
            raise TypeError("Expected an inline preview snapshot.")
        with self._preview_lock:
            if self.get(task_id).status == Status.RUNNING:
                self._previews[task_id] = snapshot

    def _settle(self, task_id, **changes):
        with self._preview_lock:
            task = self._update(task_id, **changes)
            self._previews.pop(task_id, None)
            self._progress.pop(task_id, None)
        if task_id in self._waiting:
            self._changed.add(task_id)
        return task

    def finish(self, task_id, *, error=None):
        if self.get(task_id).status != Status.RUNNING:
            raise ValueError("Only a running task can finish.")
        if error is not None:
            try:
                message = str(error) if isinstance(error, Exception) or type(error) is str else type(error).__name__
            except BaseException:
                message = type(error).__name__
            return self._settle(task_id, status=Status.FAILED, error=message)
        return self._settle(task_id, status=Status.SUCCEEDED, progress=1)

    def cancel(self, task_id):
        self._allow_mutation()
        if task_id in self._active:
            self._active[task_id].stop.set()
            return self._settle(task_id, status=Status.CANCELLING)
        task = self.get(task_id)
        if task.status not in (Status.PENDING, Status.RUNNING):
            raise ValueError("Task is already terminal.")
        job = self._jobs.pop(task_id, None)
        if job is not None:
            self._release(task_id, job, "cancelled")
        if job is not None and job.remaining:
            for dependency in task.dependencies:
                waiting = self._waiting.get(dependency)
                if waiting is not None:
                    waiting.discard(task_id)
                    if not waiting:
                        del self._waiting[dependency]
        return self._settle(task_id, status=Status.CANCELLED)

    def submit(self, task_id, work, dependencies=(), *, timeout=None, slots=1, memory_bytes=0,
               request=None, workload="foreground", plan=None, min_slots=None, start_wait=0.,
               result_reserve_bytes=None):
        """Queue work(context). Optionally wait for CPU capacity and bound the retained result separately."""
        return self._submit(task_id, work, dependencies, timeout=timeout, slots=slots,
                            memory_bytes=memory_bytes, request=request, workload=workload,
                            plan=plan, min_slots=min_slots, collect=True, start_wait=start_wait,
                            result_reserve_bytes=result_reserve_bytes)

    def _submit(self, task_id, work, dependencies=(), *, timeout=None, slots=1, memory_bytes=0,
                request=None, workload="foreground", plan=None, min_slots=None, collect, start_wait=0.,
                result_reserve_bytes=None, defer=False, input_bytes=0):
        if self._learning:
            if request is not None or plan is not None or min_slots is not None or slots != 1 or memory_bytes:
                raise ValueError("An adaptive queue owns the placement plan.")
            plan = self._learning.plan
        if self._closed or not callable(work):
            raise ValueError("Expected an open manager and callable.")
        if result_reserve_bytes is not None and (
                type(result_reserve_bytes) is not int or not self._hold_results or self._result_bytes is None
                or not 0 <= result_reserve_bytes <= self._result_bytes):
            raise ValueError("A result reservation must fit a bounded hold queue.")
        if min_slots is not None and (self._group is None or plan is not None
                                      or type(min_slots) is not int or min_slots < 1):
            raise ValueError("A flexible width requires a managed request without a placement plan.")
        if type(start_wait) not in (int, float) or start_wait:
            from ..resources.policy import _number
            _number(start_wait)
            if self._group is None or self._group.machine is None or (plan is None and min_slots is None):
                raise ValueError("A startup wait requires machine-managed CPU alternatives or min_slots.")
        admission = None
        priority = 0
        if self._group is not None:
            from ..resources import Resources
            from ..resources.execution import _PRIORITY
            from ..resources.execution import Admission
            from ..resources.budget import _validate
            width = min(self.max_active, self._group._host._width(workload))
            if self._group._scope.closed:
                raise ValueError("Resource group closed.")
            if request is not None or plan is not None:
                if slots != 1 or memory_bytes != 0:
                    raise ValueError("Specify a single resource request.")
                if plan is not None:
                    from ..resources.hardware import ExecutionPlan
                    if type(plan) is not ExecutionPlan or request is not None:
                        raise ValueError("Expected a single execution plan.")
                    if input_bytes:
                        # The durable stream loads one contiguous input after
                        # admission. Keep the saved placement plan immutable.
                        plan = replace(plan, options=tuple(
                            replace(item, resources=replace(item.resources, memory_bytes=input_bytes))
                            if item.resources.memory_bytes < input_bytes else item for item in plan.options))
                    plan = replace(plan, options=tuple(option for option in plan.options
                                                       if option.resources.slots <= width and
                                                       not option.resources.exceeds(self._group.limits)))
                    request = plan.options[0].resources
            else:
                request = Resources(slots, memory_bytes)
            _validate(request, self._group.limits)
            slots, memory_bytes = request.slots, request.memory_bytes
            if (min_slots or slots) > min(width, slots):
                raise ValueError("Request exceeds permanent workload width.")
            admission = Admission(self._group, request, workload, plan, min_slots, start_wait=start_wait)
            admission.wait_gate = self._wait_gate
            admission.learning = self._learning
            # Each priority band buys a bounded head start over older work.
            priority = _PRIORITY[workload]
        elif request is not None or plan is not None or workload != "foreground":
            raise ValueError("Composite scheduling requires a resource group.")
        if type(slots) is not int or not 1 <= slots <= self.max_active:
            raise ValueError("Task reservation must fit the worker budget.")
        if type(memory_bytes) is not int or memory_bytes < 0 or (
                memory_bytes and (self._budget is None or memory_bytes > self._budget.limit)):
            raise ValueError("Task reservation must fit a configured memory budget.")
        if self._max_outstanding is not None and len(self._jobs) + len(self._active) >= self._max_outstanding:
            from ..resources import ResourceBusy
            raise ResourceBusy("outstanding")
        if admission:
            admission.pin_input()
            slots, memory_bytes = admission.request.slots, admission.request.memory_bytes
        try:
            task = self.add(task_id, dependencies)
        except BaseException:
            if admission:
                admission.unpin_input()
            raise
        pending = []
        for dependency in task.dependencies:
            status = self.get(dependency).status
            if status in (Status.FAILED, Status.CANCELLING, Status.CANCELLED):
                if admission:
                    admission.unpin_input()
                self.cancel(task_id)
                break
            if status != Status.SUCCEEDED:
                pending.append(dependency)
        else:
            order = self._sequence + priority
            self._jobs[task_id] = _Job(work, timeout, slots, memory_bytes, order, len(pending),
                                       _queued_trace(), admission, result_reserve_bytes)
            for dependency in pending:
                self._waiting.setdefault(dependency, set()).add(task_id)
            if not pending:
                heappush(self._ready, (order, task_id))
        if defer:
            return task
        if collect:
            self.poll()
        else:
            self._dispatch_ready()
        return task

    def _resolve_dependencies(self):
        # A cancellation may itself wake dependents. Drain even when all slots are busy.
        while self._changed:
            dependency = self._changed.pop()
            succeeded = self.get(dependency).status == Status.SUCCEEDED
            for task_id in self._waiting.pop(dependency, ()):
                if not succeeded:
                    self.cancel(task_id)
                    continue
                job = self._jobs[task_id]
                job.remaining -= 1
                if not job.remaining:
                    heappush(self._ready, (job.order, task_id))

    def _execute(self, task_id, job, stop):
        from ..runtime.context import ExecutionContext

        size = job.memory_bytes if job.admission else (job.memory_bytes or None)
        with (_worker_trace(job.trace), _participating(self), _task_memory(self._budget, size) as memory,
              job.admission.activate(memory) if job.admission else nullcontext()):
            context = ExecutionContext(cancelled=stop.is_set, timeout=job.timeout, slots=job.slots,
                                       partial=lambda value: self.report_preview(task_id, value),
                                       progress=lambda value: self._notify(task_id, value))
            with context.activate():
                result = job.work(context)
                context.checkpoint()
                return result

    def _notify(self, task_id, value):
        with self._preview_lock:
            if self.get(task_id).status == Status.RUNNING:
                counters = _counters()
                if counters is not None:
                    counters.progress_updates += 1
                    counters.coalesced_updates += int(task_id in self._progress)
                self._progress[task_id] = value

    def _ready_head(self):
        while self._ready:
            _, task_id = self._ready[0]
            if task_id in self._jobs:
                return task_id
            heappop(self._ready)  # Cancelled after becoming ready.
        return None

    def resources(self):
        """Owner snapshot. Does not collect results, run jobs or acquire memory."""
        slots = self._active_slots()
        states = [job.admission.cpu_state for job in self._active.values() if job.admission]
        reserved = sum(job.memory_bytes for job in self._active.values())
        usage = self._budget.usage() if self._budget is not None else None
        head = self._ready_head()
        reason = None
        if head is not None:
            job = self._jobs[head]
            if self._learning:
                reason = job.admission.reason
            elif job.slots > self.max_active - slots:
                reason = "slots"
            elif self._results_block(job.memory_bytes, job.result_reserve_bytes):
                reason = "results"
            elif job.admission:
                reason = job.admission.reason
            elif usage is not None and job.memory_bytes > usage.available:
                reason = "memory"
        return TaskResources(self.max_active, self._max_outstanding, len(self._active), len(self._jobs),
                             slots, reserved, usage, head if reason else None, reason,
                             len(self._results), self._retained, len(self._progress), self._reserved_results(),
                             states.count("waiting"), states.count("resuming"),
                             sum(r.admission.held.disk_bytes for r in self._active.values() if r.admission),
                             sum(r.admission.held.files for r in self._active.values() if r.admission))

    def resource_report(self, task_id):
        """One of the most recent 256 completed managed jobs. Contains no payload."""
        return self._reports[task_id]

    def _release(self, task_id, job, status):
        if job.admission:
            if job.admission.start is None:
                self._group._host._withdraw(self, job.admission)
            if self._machine_waiter is job.admission:
                self._machine_waiter = None
            self._reports[task_id] = job.admission.release(status)
            if len(self._reports) > self._report_limit:
                self._reports.popitem(last=False)
        elif isinstance(job, _Running) and job.memory_bytes:
            self._budget._release(job.memory_bytes)

    def continuation(self):
        """Preview an adaptive queue's next admission. No job is submitted or restarted."""
        self._allow_mutation()
        if self._closed or not self._learning:
            raise ValueError("Expected an open adaptive queue.")
        return self._learning.update()

    def memory_warning(self, *, previous_workers):
        """Report a memory stop, including one observed before this queue was created."""
        self._allow_mutation()
        if self._closed or not self._learning:
            raise ValueError("Expected an open adaptive queue.")
        if type(previous_workers) is not int or previous_workers < 1:
            raise ValueError("Expected a positive interrupted worker count.")
        return self._learning.update(previous_workers=previous_workers)

    def poll(self):
        """Collect completions and dispatch ready jobs using FIFO or managed priority."""
        self._allow_mutation()
        with self._preview_lock:
            progress, self._progress = self._progress, {}
        for task_id, value in progress.items():
            if self.get(task_id).status == Status.RUNNING:
                self.report(task_id, value)
        for task_id, running in tuple(self._active.items()):
            if not running.future.done():
                continue
            del self._active[task_id]
            if running.stop.is_set():
                self._release(task_id, running, "cancelled")
                self._settle(task_id, status=Status.CANCELLED)
                continue
            error = running.future.exception()
            if error is not None:
                if self._learning and isinstance(error, MemoryError):
                    self._learning.completed(running.admission, memory_error=True)
                self._release(task_id, running, "failed")
                self.finish(task_id, error=error)
            else:
                try:
                    size = self._measure(running.future.result())
                    if running.result_reserve_bytes is not None and size > running.result_reserve_bytes:
                        raise BufferError("Result exceeds its declared reservation.")
                except BaseException as error:
                    self._release(task_id, running, "retention_failed")
                    self.finish(task_id, error=error)
                    continue
                retired = []
                if running.admission:
                    running.admission.release_machine()
                with self._budget._lock if self._group else nullcontext():
                    self._release(task_id, running, "completed")
                    try:
                        if size is not None:
                            self._retain(task_id, running.future.result(), size, retired)
                    except BaseException as error:
                        if running.admission:
                            self._reports[task_id] = replace(self._reports[task_id], status="retention_failed")
                        self.finish(task_id, error=error)
                    else:
                        self.finish(task_id)
                        if self._learning:
                            self._learning.completed(running.admission)
                retired.clear()
        self._resolve_dependencies()
        if self._active and not self._closed and not self._learning and self._group is not None:
            # Adaptive queues already refresh the shared budget in update().
            machine = self._group.machine
            if machine is not None:
                machine._poll_active(deferred=any(r.admission.defer_probe for r in self._active.values()))
        if self._learning and not self._closed:
            from ..resources import MachineError, ResourceBusy
            try:
                decision = self._learning.update()
                reason = decision.reason if not decision.workers else None
            except ResourceBusy as error:
                reason = error.resource
            except MachineError as error:
                # Match normal admission failure. Do not leave an apparently
                # rejected submission queued for an implicit future launch.
                if (head := self._ready_head()) is None:
                    raise
                self._fail_admission(head, error)
                return
            if reason:
                if self._machine_waiter is not None:
                    self._machine_waiter.release_machine()
                    self._machine_waiter = None
                if (head := self._ready_head()) is not None:
                    self._jobs[head].admission.reason = reason
                return
        self._dispatch_ready()

    def _active_slots(self):
        return sum(job.admission.held.slots if job.admission else job.slots for job in self._active.values())

    def _dispatch_ready(self):
        # Directly constructed managers may have a narrower limit than their
        # backing group. Only the group can enforce concurrent returns atomically.
        if self._group is not None and self.max_active < self._group.limits.slots:
            free_slots = self.max_active - sum(job.slots for job in self._active.values())
        else:
            free_slots = self.max_active - self._active_slots()
        deferred = []
        try:
            self._dispatch(free_slots, deferred)
        finally:
            for entry in deferred:
                heappush(self._ready, entry)

    def _fail_admission(self, task_id, error):
        heappop(self._ready)
        self._release(task_id, self._jobs.pop(task_id), "admission_failed")
        self._settle(task_id, status=Status.FAILED, error=str(error), admission_error=error.code)
        self._resolve_dependencies()

    def _result_charge(self, memory_bytes, reserve):
        if reserve is not None:
            return reserve
        # Preserve the conservative working-set estimate for existing clients.
        return min(memory_bytes or self._result_bytes, self._result_bytes)

    def _reserved_results(self):
        if not self._hold_results or self._result_bytes is None:
            return 0
        return sum(self._result_charge(r.memory_bytes, r.result_reserve_bytes) for r in self._active.values())

    def _results_block(self, memory_bytes, reserve):
        if not self._hold_results:
            return False
        # A running task will also need a result slot when it completes.
        if self._max_results is not None and len(self._results) + len(self._active) >= self._max_results:
            return True
        if self._result_bytes is None:
            return False
        # Future output occupies queue capacity only. The live working set
        # already covers production and stays charged through worker exit.
        requested = self._result_charge(memory_bytes, reserve)
        return self._retained + self._reserved_results() + requested > self._result_bytes

    def _dispatch(self, free_slots, deferred):
        if self._group and self._ready:
            from ..resources.machine import MachineError
            host = self._group._host
            usage = host.usage()
            if usage.used.slots >= usage.slot_limit:
                if (head := self._ready_head()) is not None:
                    job = self._jobs[head]
                    job.admission.reason = "slots" if usage.used.slots == host.limits.slots else "policy"
                    if job.admission.reason == "slots" and not self._results_block(
                            job.memory_bytes, job.result_reserve_bytes):
                        with host._lock:
                            host._wait_turn(self, job.admission, job.admission.request, "slots")
                return
        while free_slots > 0 and len(self._active) < self._pool_limit and (task_id := self._ready_head()) is not None:
            job = self._jobs[task_id]
            if not self._learning and self._results_block(job.memory_bytes, job.result_reserve_bytes):
                if job.admission:
                    job.admission.reason = "results"
                break
            if job.admission:
                if self._machine_waiter is not None and self._machine_waiter is not job.admission:
                    self._machine_waiter.release_machine()
                    self._machine_waiter = None
                try:
                    admitted = job.admission.acquire(free_slots, self, job.result_reserve_bytes)
                except MachineError as error:
                    self._fail_admission(task_id, error)
                    continue
                if not admitted:
                    if job.admission.machine_lease is not None:
                        self._machine_waiter = job.admission
                        break
                    if self._learning or job.admission.reason in ("machine_busy", "queue_turn"):
                        break
                    if self._active and self._sequence - job.order >= 32:
                        # Let existing workers drain for an older wide request.
                        break
                    deferred.append(heappop(self._ready))
                    continue
                self._machine_waiter = None
                grant = job.admission.granted
                job.slots, job.memory_bytes = grant.slots, grant.memory_bytes
            elif job.slots > free_slots:
                break
            elif job.memory_bytes and not self._budget._try_acquire(job.memory_bytes):
                break
            heappop(self._ready)
            del self._jobs[task_id]
            stop = Event()
            try:
                self.start(task_id)
                if self._pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    self._pool = ThreadPoolExecutor(max_workers=self._pool_limit)
                # A new worker may inherit the submitting thread's context.
                # Reused workers must also drop variables set by previous jobs.
                future = Context().run(self._pool.submit, Context().run, self._execute, task_id, job, stop)
            except BaseException as error:
                stop.set()
                if job.admission:
                    self._release(task_id, job, "dispatch_failed")
                elif job.memory_bytes:
                    self._budget._release(job.memory_bytes)
                self._settle(task_id, status=Status.FAILED, error=str(error))
                self._resolve_dependencies()
                if not isinstance(error, Exception):
                    raise
                continue
            self._active[task_id] = _Running(future, stop, job.slots, job.memory_bytes, job.admission,
                                             job.result_reserve_bytes)
            free_slots -= job.slots

    def history(self):
        return tuple(self._tasks.values())

    @classmethod
    def from_history(cls, history, **options):
        """Recover local attempt identities after host loss, without restarting work."""
        manager = cls(**options)
        for task in history:
            if (type(task) is not Task or type(task.status) is not Status
                    or type(task.dependencies) is not tuple or type(task.error) is not str
                    or type(task.progress) not in (int, float) or not 0 <= task.progress <= 1):
                raise ValueError("Invalid task history.")
            manager.add(task.task_id, task.dependencies)
            if task.status in (Status.PENDING, Status.RUNNING, Status.CANCELLING):
                task = replace(task, status=Status.CANCELLED, error="Interrupted")
            manager._tasks[task.task_id] = task
        return manager

    def retained_ids(self):
        """Result IDs available to this owner in collection order, without polling."""
        return tuple(self._results)

    def result(self, task_id):
        return self._results[task_id][0]

    def take_result(self, task_id):
        """Transfer ownership of a completed result, preserving status and dependencies."""
        self._allow_mutation()
        with self._budget._lock if self._group else nullcontext():
            value, size = self._results.pop(task_id)
            self._retained -= size
            if self._group:
                self._group._results(-size)
        return value

    def discard_result(self, task_id):
        if task_id in self._results:
            self.take_result(task_id)

    def _measure(self, value):
        if self._max_results == 0:
            return
        if self._result_size is not None:
            self._measuring = True
            try:
                with _participating(self):
                    size = copy_context().run(self._result_size, value)
            finally:
                self._measuring = False
        elif isinstance(value, ProjectChange):
            size = _inline_bytes(value)
        elif isinstance(value, Snapshot):
            size = len(value.payload)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            size = memoryview(value).nbytes
        elif self._result_bytes is not None:
            raise TypeError("A result_size function is required for this result type.")
        else:
            size = 0
        if type(size) is not int or size < 0:
            raise ValueError("Invalid result size.")
        if self._result_bytes is not None and size > self._result_bytes:
            raise MemoryError("Result exceeds retention budget.")
        return size

    def _trim_results(self, limit, retired, *, adding=False):
        while ((adding and self._max_results is not None and len(self._results) >= self._max_results)
               or (limit is not None and self._retained > limit)):
            _, (value, size) = self._results.popitem(last=False)
            retired.append(value)
            self._retained -= size

    def _retain(self, task_id, value, size, retired):
        # A completed result can be larger than its former working grant. Hold
        # surplus slots in escrow until the queue's own byte limits also pass.
        if self._group and size and self._hold_results:
            with self._group._host._make_room(self._group._path, size, "result") as ready:
                if not ready:
                    raise MemoryError("Result exceeds available group memory.")
                return self._store_result(task_id, value, size, retired)
        self._store_result(task_id, value, size, retired)

    def _store_result(self, task_id, value, size, retired):
        previous = self._retained
        limit = self._result_bytes
        if self._group:
            capacity = previous + self._group._host._capacity(self._group._path)
            if size > capacity:
                raise MemoryError("Result exceeds available group memory.")
            limit = capacity if limit is None else min(limit, capacity)
        if self._hold_results:
            if self._result_bytes is not None:
                # A legacy producer can exceed its heuristic. Protect explicit
                # reservations of other active jobs even when it finishes first.
                reserved = sum(job.result_reserve_bytes or 0 for job in self._active.values())
                limit = min(limit, self._result_bytes - reserved)
            if limit is not None and previous + size > limit:
                raise MemoryError("Result does not fit alongside retained results.")
        else:
            self._trim_results(None if limit is None else limit - size, retired, adding=True)
        self._results[task_id] = (value, size)
        self._retained += size
        if self._group:
            self._group._results(self._retained - previous)

    def _charge_to_scope(self, task_id, scope):
        """Keep a ready action retryable while its scope owns the bytes through commit."""
        with scope._guard(), self._group._host._lock:
            value, size = self._results[task_id]
            charge = self._group._own_result(scope, size, transfer=True)
            self._results[task_id] = (value, 0)
            self._retained -= size
            return charge

    def _retire_preview(self, task_id, owner=None):
        # A private preview queue never exposes history or accepts dependencies.
        # Drain the final progress notification before removing its task record.
        self.poll()
        if owner is not None and task_id in self._results:
            value, size = self._results[task_id]
            owner(size)
            del self._results[task_id]
            self._retained -= size
            self._retire_private(task_id)
            return value
        return self._retire_private(task_id)

    def _retire_private(self, task_id):
        """Forget a terminal, dependency-free task after the private owner's poll."""
        if task_id in self._active or task_id in self._jobs or task_id in self._waiting:
            raise RuntimeError("Cannot forget an outstanding job.")
        del self._tasks[task_id]
        return self.take_result(task_id) if task_id in self._results else None

    def _try_managed(self, task_id, work, request, workload, minimum):
        """One admission on a private queue. Hold every grant until the owner's next poll."""
        self._submit(task_id, work, request=request, workload=workload,
                     min_slots=minimum, collect=False)
        if self.get(task_id).status is Status.PENDING:
            reason = self.resources().blocked_by or "capacity"
            self.cancel(task_id)
            self._ready_head()
            self._retire_private(task_id)
            return 0, reason
        running = self._active.get(task_id)
        # A dispatch failure has a terminal record to collect on the next poll.
        return running.slots if running else 0, None

    def stop(self):
        """Stop admissions and cancel both submitted jobs and manual workflow steps."""
        self._allow_mutation()
        if self._closed:
            return
        self._closed = True
        if self._group:
            self._group._host._withdraw(self)
        for task in self._tasks.values():
            if task.status in (Status.PENDING, Status.RUNNING):
                self.cancel(task.task_id)

    def close(self):
        """Cancel queued/active jobs, wait for their actual exit and retain history."""
        _check_shutdown((id(self),))
        if self._lifetime is not None and not self._lifetime.closed:
            return self._lifetime.close()
        self.stop()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self.poll()
        if self._group:
            with self._budget._lock:
                self._group._results(-self._retained)
                self._retained = 0
                retired, self._results = self._results, OrderedDict()
            retired.clear()


from .preview import LatestPreview, PreviewResult
from .stream import BatchProcessor, TaskCompletion, TaskStream
from .durable import DurableCompletion, DurableTaskStream
from .stream_log import StreamCommitUnknown, StreamEntry, StreamInvalid, StreamOwnerBusy, StreamRecovery
