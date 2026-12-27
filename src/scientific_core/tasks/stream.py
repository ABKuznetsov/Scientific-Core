"""Bounded owner-driven stream of independent work and small result receipts."""
from dataclasses import dataclass
from heapq import heapify
from itertools import islice
from time import monotonic
from typing import TYPE_CHECKING

from . import Status
from ..lifecycle import ScopeClosed

if TYPE_CHECKING:
    from ..resources import ResourceReport


class ReceiptMemoryError(BufferError):
    """The consumer and the retained delivery exceed the group budget."""


@dataclass(frozen=True, slots=True)
class TaskCompletion:
    """One terminal outcome identified by its zero-based submission index."""
    index: int
    status: Status
    receipt: bytes | None
    error: str
    report: "ResourceReport"


def _bounded(items, limit):
    rows = tuple(islice(items, limit + 1))
    if not rows:
        raise ValueError("Expected at least one input.")
    if len(rows) > limit:
        from ..resources import ResourceBusy
        raise ResourceBusy("outstanding")
    return rows


def _consumer_request(group, request, workload):
    from ..resources import Resources, WORKLOADS
    from ..resources.budget import _validate
    if request is None:
        request = Resources(1)
    _validate(request, group.limits)
    if (type(workload) is not str or workload not in WORKLOADS or
            not 1 <= request.slots <= group._host._width(workload) or
            group.machine is not None and not group.machine._fits(request)):
        raise ValueError("Invalid batch consumer workload or permanent resource limit.")
    return request


def _consume(stream, group, consume, request, workload, flush):
    from ..resources import ResourceBusy
    if stream._processor is not None:
        raise RuntimeError("The background processor owns the delivery.")
    if not callable(consume):
        raise TypeError("Expected a callable batch consumer.")
    request = _consumer_request(group, request, workload)
    batch = stream.poll(flush=flush)
    if not batch:
        return False
    if request.memory_bytes + group.retained_bytes > group.limits.memory_bytes:
        raise ReceiptMemoryError("The consumer and retained receipts cannot fit together.")
    entered = False

    def invoke(ctx):
        nonlocal entered
        entered = True
        return consume(ctx, batch)

    try:
        accepted = group.run(invoke, request=request, workload=workload)
    except ResourceBusy:
        if entered:
            raise
        return False
    if accepted is not True:
        return False
    stream.acknowledge(batch)
    return True


def _retire_probes(queue):
    # A sealed, fully acknowledged stream cannot request a new grant.
    # Its application and the machine budget may live much longer.
    machine = queue._group.machine
    if machine is not None:
        queue._group._calls.page = None
        machine._detach_queue(id(queue._lifetime))


class BatchProcessor:
    """One background consumer and an optional final step for a single logical stream."""

    def __init__(self, stream, group, consume, finalize, request, final_request, workload, min_slots):
        stream._open()
        if stream._processor is not None:
            raise RuntimeError("This stream already has a processor.")
        if not callable(consume) or finalize is not None and not callable(finalize):
            raise TypeError("Expected a callable consumer and optional finalizer.")
        self._request = _consumer_request(group, request, workload)
        if min_slots is not None and (type(min_slots) is not int or not 1 <= min_slots <= self._request.slots):
            raise ValueError("Invalid minimum consumer width.")
        self._minimum = min_slots
        self._final_minimum = min_slots if final_request is None else None
        self._final_request = (self._request if final_request is None else
                               _consumer_request(group, final_request, workload))
        self._stream, self._group = stream, group
        self._consume, self._finalize, self._workload = consume, finalize, workload
        self._batch = self._stage = self._error = None
        self._processed, self._done = 0, False
        self._worker = group.queue(max_outstanding=1, max_results=0)
        self._worker._lifetime.defer(self._release)
        stream._processor = self

    @property
    def processed(self):
        """Rows acknowledged by this processor in the current session."""
        return self._processed

    @property
    def done(self):
        return self._done

    def _submit(self, batch):
        stage = "partial" if batch else "final"
        request = self._request if batch else self._final_request
        callback = self._consume if batch else self._finalize
        if request.memory_bytes + self._group.retained_bytes > self._group.limits.memory_bytes:
            raise ReceiptMemoryError("The consumer and retained receipts cannot fit together.")

        def execute(ctx):
            ctx.checkpoint()
            committed = callback(ctx, batch) if batch else callback(ctx)
            if committed is not True:
                raise RuntimeError("Batch handler did not confirm the commit.")

        self._worker.submit(stage, execute, request=request, workload=self._workload,
                            min_slots=self._minimum if batch else self._final_minimum)
        self._stage, self._batch = stage, batch

    def poll(self):
        """Drive both stages without joining a worker. True means finalization succeeded."""
        manager, stream = self._worker, self._stream
        manager._allow_mutation()
        if manager._closed:
            raise ScopeClosed("Batch processor closed.")
        if self._error is not None:
            raise RuntimeError(self._error)
        if self._done:
            return True
        if self._stage:
            manager.poll()
            task = manager.get(self._stage)
            if task.status in (Status.PENDING, Status.RUNNING, Status.CANCELLING):
                stream.poll()
                if (task.status is Status.PENDING and self._batch and
                        self._request.memory_bytes + self._group.retained_bytes > self._group.limits.memory_bytes):
                    # More live completions may have arrived after we queued the consumer.
                    manager.cancel(self._stage)
                    self._error = "The pending handler no longer fits alongside retained receipts."
                    raise ReceiptMemoryError(self._error)
                return False
            if task.status is not Status.SUCCEEDED:
                self._error = f"{self._stage} processing failed. {task.error or task.status.value}"
                raise RuntimeError(self._error)
            if self._batch:
                # The worker may commit external effects. Only the owner can release the delivery.
                stream._acknowledge(self._batch)
                self._processed += len(self._batch)
            else:
                self._done = True
            manager._retire_private(self._stage)
            self._stage = self._batch = None
            if self._done:
                _retire_probes(manager)
                return True
        batch = stream._poll(False, idle=self)
        if batch:
            self._submit(batch)
        elif stream.done:
            if self._finalize is None:
                self._done = True
                _retire_probes(manager)
            else:
                self._submit(None)
        return self._done

    def _release(self):
        self._stream._processor = None
        self._consume = self._finalize = self._batch = self._stream = None

    def close(self):
        """Join this consumer. An unconfirmed delivery remains with the stream."""
        self._worker.close()


def _idle(group, processor):
    # A hint after refilling the producer. Actual admission rechecks UARM, including other processes.
    host = group._host
    slots = processor._minimum or processor._request.slots
    with host._lock:
        limit = host._slot_limit(host._controller.current(), processor._workload)
        return (all(n._used.slots + slots <= n.limits.slots for n in group._path) and
                host._used.slots + slots <= limit and
                processor._request.memory_bytes <= host._capacity(group._path))


class TaskStream:
    """A private managed queue. Only the owner submits, polls and acknowledges."""

    def __init__(self, group, *, capacity, batch_size, receipt_bytes, result_bytes, batch_timeout,
                 store, limits, plan, profile):
        from ..resources import ExecutionPlan
        from ..resources.policy import _number
        if any(type(n) is not int or n < 1 for n in (capacity, batch_size, receipt_bytes)) or batch_size > capacity:
            raise ValueError("Expected positive stream limits and a batch that fits capacity.")
        if store is not None and not callable(store):
            raise ValueError("Expected a callable receipt writer.")
        if (plan is not None and type(plan) is not ExecutionPlan) or (profile is not None and plan is None):
            raise ValueError("Expected an execution plan for adaptive work.")
        if batch_timeout is not None:
            _number(batch_timeout)
        if result_bytes is None:
            result_bytes = capacity * receipt_bytes
        if type(result_bytes) is not int or result_bytes < 1:
            raise ValueError("Expected a positive result budget.")
        options = dict(limits=limits, max_outstanding=capacity, max_results=capacity, result_bytes=result_bytes)
        queue = (group.queue(**options) if profile is None else
                 group.adaptive_queue(profile, plan, **options))
        self._queue = queue
        # Every stream job is managed. Its release report is its collection-order
        # entry, retained until acknowledgement, including failed/cancelled jobs.
        queue._report_limit = capacity
        self._capacity, self._batch_size = capacity, batch_size
        self._plan = plan if profile is None else None
        self._store, self._receipt_bytes = store, min(receipt_bytes, result_bytes)
        self._timeout, self._collected = batch_timeout, {}
        self._batch = None
        self._processor = None
        self._sealed = False
        queue._lifetime.defer(self._release)

    def _open(self):
        self._queue._allow_mutation()
        if self._queue._closed:
            raise ScopeClosed("Task stream closed.")

    @property
    def available(self):
        """Unoccupied entries, excluding all jobs whose outcomes are still unacknowledged."""
        return 0 if self._sealed or self._queue._closed else self._capacity - len(self._queue._tasks)

    @property
    def done(self):
        return self._sealed and not self._queue._tasks

    def resources(self):
        return self._queue.resources()

    def _record_times(self):
        if self._timeout is not None:
            # submit and cancel can collect jobs too, even behind an unacknowledged batch.
            now = monotonic()
            for name in reversed(self._queue._reports):
                if name in self._collected:
                    break
                self._collected[name] = now

    def submit(self, work, *, slots=1, memory_bytes=0, request=None, min_slots=None,
               start_wait=0., workload="foreground", timeout=None, result_reserve_bytes=None):
        """Accept one independent work(context). Return its index, or raise BufferError before acceptance."""
        index = self._enqueue(work, slots=slots, memory_bytes=memory_bytes, request=request,
                              min_slots=min_slots, start_wait=start_wait, workload=workload,
                              timeout=timeout, result_reserve_bytes=result_reserve_bytes)
        self._queue.poll()
        self._record_times()
        return index

    def submit_many(self, works, *, seal=False, **options):
        """Stage a bounded series before one scheduling pass. Return indices in input order."""
        self._open()
        if self._sealed or type(seal) is not bool:
            raise ValueError("Expected open input and a boolean seal flag.")
        rows = _bounded(works, self.available)
        queue = self._queue
        start = queue._sequence
        try:
            indices = tuple(self._enqueue(work, **options) for work in rows)
        except BaseException:
            # Nothing has been dispatched. Only private, dependency-free entries are staged.
            for index in range(start, queue._sequence):
                name = str(index)
                job = queue._jobs.pop(name, None)
                if job:
                    job.admission.unpin_input()
                del queue._tasks[name]
            queue._sequence = start
            queue._ready[:] = [item for item in queue._ready if item[1] in queue._jobs]
            heapify(queue._ready)
            raise
        if seal:
            self.seal()
        queue.poll()
        self._record_times()
        return indices

    def _enqueue(self, work, *, slots=1, memory_bytes=0, request=None, min_slots=None,
                 start_wait=0., workload="foreground", timeout=None, result_reserve_bytes=None,
                 input_bytes=0):
        self._open()
        if self._sealed or not callable(work):
            raise ValueError("Expected an open input and callable work.")
        if not self.available:
            from ..resources import ResourceBusy
            raise ResourceBusy("outstanding")
        queue = self._queue
        index = queue._sequence
        store, limit = self._store, self._receipt_bytes
        if result_reserve_bytes is None:
            result_reserve_bytes = limit
        if type(result_reserve_bytes) is not int or not 0 <= result_reserve_bytes <= limit:
            raise ValueError("The result reservation must fit the receipt limit.")

        def execute(ctx):
            ctx.checkpoint()
            value = work(ctx)
            try:
                ctx.checkpoint()
                receipt = value if store is None else store(ctx, index, value)
            finally:
                del value
            if type(receipt) is not bytes:
                raise TypeError("Expected an immutable bytes receipt.")
            return receipt

        queue._submit(str(index), execute, slots=slots, memory_bytes=memory_bytes,
                      request=request, min_slots=min_slots, start_wait=start_wait,
                      workload=workload, timeout=timeout, plan=self._plan,
                      result_reserve_bytes=result_reserve_bytes, collect=True, defer=True, input_bytes=input_bytes)
        return index

    def seal(self):
        """End input without cancelling accepted work. Flush the last partial batch on poll."""
        self._open()
        self._sealed = True
        if self.done:
            _retire_probes(self._queue)

    def cancel(self, index):
        self._open()
        if type(index) is not int or index < 0:
            raise ValueError("Expected a submission index.")
        task = self._queue.cancel(str(index))
        self._record_times()
        return task

    def poll(self, *, flush=False):
        """Refill free slots first. Return the same tuple until acknowledged, or None."""
        return self._poll(flush)

    def _poll(self, flush, *, idle=None):
        self._open()
        if type(flush) is not bool:
            raise ValueError("Expected a boolean flush flag.")
        queue = self._queue
        queue.poll()
        self._record_times()
        if self._batch is not None:
            return self._batch
        ready = queue._reports
        if not ready:
            return None
        expired = self._timeout is not None and monotonic() - self._collected[next(iter(ready))] >= self._timeout
        if len(ready) < self._batch_size and not flush and not expired and not (
                idle and _idle(queue._group, idle)):
            if queue._active:
                return None
            if queue._jobs:
                # A partial batch can itself occupy the memory the next job needs.
                if queue.resources().blocked_by not in ("results", "memory_bytes"):
                    return None
            elif not self._sealed:
                return None
        outcome = []
        for name in islice(ready, self._batch_size):
            task = queue.get(name)
            receipt = queue.result(name) if task.status is Status.SUCCEEDED else None
            outcome.append(TaskCompletion(int(name), task.status, receipt, task.error, ready[name]))
        self._batch = tuple(outcome)
        return self._batch

    def processor(self, consume, *, finalize=None, request=None, min_slots=None, final_request=None,
                  workload="background"):
        """Use spare capacity for partial deliveries, then finish the sealed series."""
        return BatchProcessor(self, self._queue._group, consume, finalize, request, final_request,
                              workload, min_slots)

    def process_batch(self, consume, *, request=None, workload="foreground", flush=False):
        """Run one short owner-side consumer under UARM. Acknowledge only on explicit True."""
        return _consume(self, self._queue._group, consume, request, workload, flush)

    def acknowledge(self, batch):
        """Drop only the exact tuple last returned to this owner."""
        if self._processor is not None:
            raise RuntimeError("The background processor owns the delivery.")
        self._acknowledge(batch)

    def _acknowledge(self, batch):
        self._open()
        if batch is None or batch is not self._batch:
            raise ValueError("Unknown or already acknowledged result batch.")
        queue = self._queue
        for row in batch:
            name = str(row.index)
            queue._retire_private(name)
            del queue._reports[name]
            self._collected.pop(name, None)
        # Cancelled pending jobs leave heap tombstones. A blocked head can
        # otherwise keep them around indefinitely on a long-lived stream.
        if len(queue._ready) > len(queue._jobs):
            queue._ready[:] = [item for item in queue._ready if item[1] in queue._jobs]
            heapify(queue._ready)
        self._batch = None
        if self.done:
            _retire_probes(queue)

    def _release(self):
        self._batch = self._store = self._plan = None
        self._collected.clear()

    def close(self):
        """Stop the private queue, join live workers and discard outstanding receipts."""
        self._queue.close()
