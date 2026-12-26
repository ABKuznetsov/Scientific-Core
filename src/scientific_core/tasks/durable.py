"""Restartable independent work. The host binds trusted code on every open."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import monotonic

from . import Status
from .stream import BatchProcessor, _bounded, _consume, _idle
from .stream_log import StreamLog, _json
from ..lifecycle import ScopeClosed


@dataclass(frozen=True, slots=True)
class DurableCompletion:
    delivery_id: str
    index: int
    key: str
    status: Status
    receipt: bytes | None
    error: str


def _binding(plan, profile, store):
    from ..resources import ExecutionPlan
    if store is not None and not callable(store):
        raise ValueError("Expected a callable receipt writer.")
    if plan is not None and (type(plan) is not ExecutionPlan or plan.input_reservation is not None):
        raise ValueError("Durable jobs cannot depend on a live reservation.")
    if profile is not None and plan is None:
        raise ValueError("An adaptive profile requires a plan.")
    return sha256(_json([asdict(plan) if plan else None, profile, store is not None]).encode()).hexdigest()


def _settings(capacity, batch_size, receipt_bytes, result_bytes, batch_timeout, binding):
    from ..resources.policy import _number
    if (any(type(n) is not int or n < 1 for n in (capacity, batch_size, receipt_bytes))
            or batch_size > capacity):
        raise ValueError("Invalid stream limits.")
    if result_bytes is None:
        result_bytes = capacity * receipt_bytes
    if type(result_bytes) is not int or result_bytes < 1:
        raise ValueError("Invalid result budget.")
    if batch_timeout is not None:
        _number(batch_timeout)
    return dict(capacity=capacity, batch_size=batch_size, receipt_bytes=min(receipt_bytes, result_bytes),
                result_bytes=result_bytes, batch_timeout=batch_timeout, binding=binding)


class DurableTaskStream:
    """A single scheduler with restartable input, result commits and acknowledged deliveries."""

    def __init__(self, group, directory, operation, work, *, create, limits, plan, profile, store,
                 stream_id=None, capacity=None, batch_size=None, receipt_bytes=None, result_bytes=None,
                 batch_timeout=None, verify_receipt=None):
        if not callable(work):
            raise TypeError("Expected work(context, key, payload).")
        if verify_receipt is not None and not callable(verify_receipt):
            raise TypeError("Expected a callable receipt verifier.")
        binding = _binding(plan, profile, store)
        config = _settings(capacity, batch_size, receipt_bytes, result_bytes, batch_timeout, binding) if create else None
        log = self._inner = None
        try:
            if create:
                # Reject an incompatible live budget before creating persistent state.
                self._inner = group.task_stream(capacity=capacity, batch_size=1, receipt_bytes=1,
                                                limits=limits, plan=plan, profile=profile)
            log = StreamLog(directory, operation, create=create, config=config, stream_id=stream_id)
            self._log = log
            self._config = config = log.config
            if _settings(**config) != config or config["binding"] != binding:
                raise ValueError("Incompatible plan, adaptive profile or storage binding.")
            self._work, self._store, self._plan = work, store, plan
            # Only a zero-byte completion signal goes through the live scheduler.
            # Materialize actual receipts under the group budget at delivery time.
            if not create:
                self._inner = group.task_stream(capacity=config["capacity"], batch_size=1, receipt_bytes=1,
                                                limits=limits, plan=plan, profile=profile)
            self._group = self._inner._queue._group
            self._receipt_limit = min(config["receipt_bytes"], self._group.limits.memory_bytes)
            head, entries = log.verify(self._validate, self._group.limits.memory_bytes)
            self._delivery, self._sealed = head["delivery"], head["sealed"]
            self._count = len(entries)
            self._pending, self._live, self._interrupted, self._ready = {}, {}, {}, {}
            self._batch, self._held = None, 0
            self._processor = None
            for entry, position, options in entries:
                if entry.state == "pending":
                    self._pending[entry.key] = options
                elif entry.state == "running":
                    self._interrupted[entry.key] = replace(entry, state="interrupted")
                else:
                    if verify_receipt is not None and entry.state == "succeeded":
                        with log.transaction():
                            receipt = log.get(entry.key).receipt
                        if verify_receipt(entry.key, receipt) is not True:
                            raise ValueError("External receipt verification failed.")
                    self._ready[entry.key] = (position, monotonic())
            self._inner._queue._lifetime.defer(self._release)
        except BaseException:
            try:
                if self._inner is not None:
                    self._inner.close()
            finally:
                if log is not None:
                    log.close()
            raise

    @property
    def stream_id(self):
        return self._log.identity

    @property
    def available(self):
        return 0 if self._sealed or self._inner._queue._closed else self._config["capacity"] - self._count

    @property
    def done(self):
        return self._sealed and self._count == 0

    def _open(self):
        self._inner._open()
        self._log.check()
        if self._work is None:
            raise ScopeClosed("Durable stream closed.")

    def _validate(self, options):
        from ..resources.execution import WORKLOADS
        from ..resources.policy import _number
        slots, size, minimum = options["slots"], options["memory_bytes"], options["min_slots"]
        reserve, workload = options["result_reserve_bytes"], options["workload"]
        if (type(slots) is not int or not 1 <= slots <= self._group.limits.slots or
                type(size) is not int or not 0 <= size <= self._group.limits.memory_bytes or
                type(reserve) is not int or not 0 <= reserve <= self._receipt_limit or
                type(workload) is not str or workload not in WORKLOADS):
            raise ValueError("Invalid or incompatible stream resource request.")
        if minimum is not None and (type(minimum) is not int or not 1 <= minimum <= slots):
            raise ValueError("Invalid minimum CPU width.")
        _number(options["start_wait"])
        if options["timeout"] is not None:
            _number(options["timeout"])
        machine = self._group.machine
        if options["start_wait"] and (machine is None or minimum is None and self._plan is None or
                                      self._plan and any(i.device != "cpu" for i in self._plan.options)):
            raise ValueError("Startup preference requires a flexible machine grant.")
        width = self._group._host._width(workload)
        if self._plan is None:
            if (minimum or slots) > width or (machine and ((minimum or slots) > machine.limits.slots
                                                         or size > machine.limits.memory_bytes)):
                raise ValueError("Request cannot fit this host.")
        elif (minimum is not None or slots != 1 or size or
              not any(i.resources.slots <= width and not i.resources.exceeds(self._group.limits)
                      and (not machine or machine._fits(i.resources)) for i in self._plan.options)):
            raise ValueError("Incompatible resource plan.")

    def submit(self, key, payload, *, slots=1, memory_bytes=0, min_slots=None, start_wait=0.,
               workload="foreground", timeout=None, result_reserve_bytes=None):
        """Commit a stable key and immutable input. The first poll can dispatch the job."""
        return self._submit(((key, payload),), False, "submit", slots, memory_bytes, min_slots,
                            start_wait, workload, timeout, result_reserve_bytes)[0]

    def submit_many(self, items, *, seal=False, slots=1, memory_bytes=0, min_slots=None,
                    start_wait=0., workload="foreground", timeout=None, result_reserve_bytes=None):
        """Commit (key, bytes) pairs and optional end of input in one transaction."""
        self._open()
        if type(seal) is not bool:
            raise ValueError("Expected a boolean seal flag.")
        return self._submit(_bounded(items, self._config["capacity"]), seal, "submit_many", slots,
                            memory_bytes, min_slots, start_wait, workload, timeout, result_reserve_bytes)

    def _submit(self, items, seal, action, slots, memory_bytes, min_slots, start_wait, workload,
                timeout, result_reserve_bytes):
        self._open()
        options = dict(slots=slots, memory_bytes=memory_bytes, min_slots=min_slots, start_wait=start_wait,
                       workload=workload, timeout=timeout, result_reserve_bytes=(
                           self._receipt_limit if result_reserve_bytes is None else result_reserve_bytes))
        self._validate(options)
        accepted = self._log.submit_many(items, options, seal, action)
        for key, index, new in accepted:
            if new:
                self._pending[key] = options
                self._count += 1
        self._sealed = self._sealed or seal
        return tuple(index for _, index, _ in accepted)

    def seal(self):
        self._open()
        if not self._sealed:
            with self._log.transaction("seal") as head:
                head["sealed"] = True
            self._sealed = True

    def inspect(self, key):
        self._open()
        if key in self._interrupted:
            return self._interrupted[key]
        with self._log.transaction():
            return self._log.get(key).entry()

    def interrupted(self):
        """Attempts whose outcome was unknown at open. No automatic replay."""
        self._open()
        return tuple(self._interrupted.values())

    def _check_attempt(self, key, attempt):
        self._open()
        entry = self._interrupted.get(key)
        if entry is None or entry.attempt != attempt:
            raise ValueError("Expected a current interrupted attempt.")

    def reconcile(self, key, attempt, receipt):
        """Bind an independently verified external result to this interrupted attempt."""
        self._check_attempt(key, attempt)
        if type(receipt) is not bytes or len(receipt) > self._receipt_limit:
            raise ValueError("Reconciled receipt exceeds the live delivery budget.")
        self._log.finish(key, "succeeded", receipt=receipt, attempt=attempt)
        self._mark_ready(key)
        del self._interrupted[key]

    def retry(self, key, attempt, *, replay_safe=False):
        self._check_attempt(key, attempt)
        if replay_safe is not True:
            raise ValueError("Explicit permission for replay-safe work is required.")
        with self._log.transaction():
            self._validate(self._log.get(key).info["options"])
        self._pending[key] = self._log.retry(key, attempt)
        del self._interrupted[key]

    def cancel(self, key):
        self._open()
        if not self._log.finish(key, "cancelled"):
            return False
        for index, name in self._live.items():
            if name == key:
                if self._inner._queue.get(str(index)).status in (Status.PENDING, Status.RUNNING):
                    self._inner.cancel(index)
                return True
        self._pending.pop(key, None)
        self._interrupted.pop(key, None)
        self._mark_ready(key)
        return True

    def _run(self, ctx, key):
        ctx.checkpoint()
        job = self._log.claim(key)
        if job is None:
            return b""
        ctx.checkpoint()
        value = self._work(ctx, key, job.payload)
        try:
            ctx.checkpoint()
            receipt = value if self._store is None else self._store(ctx, key, value)
        finally:
            del value
        ctx.checkpoint()
        self._log.finish(key, "succeeded", receipt=receipt, attempt=job.info["attempt"])
        return b""

    def _mark_ready(self, key):
        with self._log.transaction():
            job = self._log.get(key)
            self._ready[key] = (job.position, monotonic())

    def _advance(self):
        while self._pending and self._inner.available:
            key = next(iter(self._pending))
            options = dict(self._pending[key], result_reserve_bytes=0)
            index = self._inner._enqueue(lambda ctx, name=key: self._run(ctx, name), **options)
            self._live[index] = key
            del self._pending[key]
        while self._live:
            batch = self._inner.poll(flush=True)
            if not batch:
                break
            row, = batch
            key = self._live[row.index]
            if row.status != Status.SUCCEEDED:
                # A committed receipt wins over a late timeout or cancellation.
                state = "cancelled" if row.status == Status.CANCELLED else "failed"
                self._log.finish(key, state, error=row.error)
            self._mark_ready(key)
            self._inner.acknowledge(batch)
            del self._live[row.index]

    def _select(self, flush):
        if not self._ready:
            return None
        keys = sorted(self._ready, key=lambda k: self._ready[k][0])
        limit = self._config["batch_size"]
        timeout = self._config["batch_timeout"]
        expired = timeout is not None and monotonic() - self._ready[keys[0]][1] >= timeout
        if len(keys) < limit and not (flush or expired or self._sealed and not self._live and not self._pending):
            return None
        budget = min(self._config["result_bytes"], self._group.limits.memory_bytes)
        chosen = []
        with self._log.transaction():
            for key in keys[:limit]:
                budget -= self._log.receipt_size(key)
                if budget < 0:
                    break
                chosen.append(key)
        return self._log.offer(chosen)

    def poll(self, *, flush=False):
        """Dispatch pending jobs, then redeliver the committed batch until acknowledged."""
        return self._poll(flush)

    def _poll(self, flush, *, idle=None):
        self._open()
        if type(flush) is not bool:
            raise ValueError("Expected a boolean flush flag.")
        self._advance()
        if self._batch is not None:
            return self._batch
        if self._delivery is None:
            spare = idle is not None and bool(self._ready) and _idle(self._group, idle)
            self._delivery = self._select(flush or spare)
        if self._delivery is None:
            return None
        keys = self._delivery["keys"]
        with self._log.transaction():
            total = sum(self._log.receipt_size(k) for k in keys)
            host = self._group._host
            with host._lock, host._make_room(self._group._path, total, "result") as ready:
                if not ready:
                    return None
                self._group._results(total)
                self._held = total
            try:
                rows = []
                for key in keys:
                    job = self._log.get(key)
                    rows.append(DurableCompletion(self._delivery["id"], job.index, key, Status(job.state),
                                                  job.receipt, job.info["error"]))
                self._batch = tuple(rows)
            except BaseException:
                self._drop()
                raise
        return self._batch

    def _drop(self):
        with self._group._host._lock:
            self._group._results(-self._held)
            self._held = 0
        self._batch = None

    def processor(self, consume, *, finalize=None, request=None, min_slots=None, final_request=None,
                  workload="background"):
        """Handle partial results from one journal and finish after all deliveries commit."""
        return BatchProcessor(self, self._group, consume, finalize, request, final_request,
                              workload, min_slots)

    def process_batch(self, consume, *, request=None, workload="foreground", flush=False):
        """Acknowledge after the owner commits the whole delivery and returns True."""
        return _consume(self, self._group, consume, request, workload, flush)

    def acknowledge(self, batch):
        if self._processor is not None:
            raise RuntimeError("The background processor owns the delivery.")
        self._acknowledge(batch)

    def _acknowledge(self, batch):
        self._open()
        if batch is None or batch is not self._batch:
            raise ValueError("Expected the current delivery.")
        self._log.acknowledge(self._delivery)
        for key in self._delivery["keys"]:
            del self._ready[key]
        self._delivery = None
        self._count -= len(batch)
        self._drop()

    def resources(self):
        return replace(self._inner.resources(), retained_bytes=self._held,
                       retained_results=len(self._batch or ()))

    def _release(self):
        self._drop()
        self._work = self._store = self._plan = None
        self._log.close()

    def close(self):
        """Drain the live scheduler. Leave the journal and outstanding deliveries intact."""
        self._inner.close()
