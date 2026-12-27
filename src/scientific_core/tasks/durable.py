"""Restartable independent work. The host binds trusted code on every open."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from time import monotonic

from . import Status
from .stream import BatchProcessor, _bounded, _consume, _idle, _retire_probes
from .stream_log import DeliveryBudgetError, StreamLog, _INLINE, _json, _read_budget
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
            head, entries, self._recovery = log.verify(self._validate, self._group)
            self._delivery, self._sealed = head["delivery"], head["sealed"]
            self._count = len(entries)
            self._pending, self._live, self._interrupted, self._ready = {}, {}, {}, {}
            self._oversize = {}
            self._input_limit = self._group.limits.memory_bytes
            if self._group.machine is not None:
                self._input_limit = min(self._input_limit, self._group.machine.limits.memory_bytes)
            self._batch, self._held = None, 0
            self._last_ready, self._gap = None, 0.
            self._processor = None
            for entry, position, options, size in entries:
                if entry.state == "pending":
                    self._remember(entry.key, options, size)
                elif entry.state == "running":
                    self._interrupted[entry.key] = replace(entry, state="interrupted")
                else:
                    if verify_receipt is not None and entry.state == "succeeded":
                        # The verifier accepts bytes, so it needs one whole receipt.
                        # No worker or second owner can write during this phase.
                        with _read_budget(self._group, log.receipt_size(entry.key), whole=True):
                            with log.transaction():
                                receipt = log.get(entry.key).receipt
                            try:
                                if verify_receipt(entry.key, receipt) is not True:
                                    raise ValueError("External receipt verification failed.")
                            finally:
                                del receipt
                    self._ready[entry.key] = (position, monotonic())
            log.activate()
            if self.done:
                _retire_probes(self._inner._queue)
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

    def _validate(self, options, automatic, *, admission=True):
        from ..resources.execution import WORKLOADS
        from ..resources.policy import _number
        slots, size, minimum = options["slots"], options["memory_bytes"], options["min_slots"]
        disk, files = options.get("disk_bytes", 0), options.get("files", 0)
        reserve, workload = options["result_reserve_bytes"], options["workload"]
        if (type(slots) is not int or slots < 1 or type(size) is not int or size < 0 or
                any(type(n) is not int or n < 0 for n in (disk, files)) or
                type(reserve) is not int or not 0 <= reserve <= self._config["receipt_bytes"] or
                type(workload) is not str or workload not in WORKLOADS):
            raise ValueError("Invalid or incompatible stream resource request.")
        if minimum is not None and (type(minimum) is not int or not 1 <= minimum <= slots):
            raise ValueError("Invalid minimum CPU width.")
        _number(options["start_wait"])
        if options["timeout"] is not None:
            _number(options["timeout"])
        if not admission:
            return
        if (slots > self._group.limits.slots or size > self._group.limits.memory_bytes or
                disk > self._group.limits.disk_bytes or files > self._group.limits.files or
                automatic is False and reserve > self._receipt_limit):
            raise ValueError("Stream resource request exceeds the current group limits.")
        machine = self._group.machine
        if options["start_wait"] and (machine is None or minimum is None and self._plan is None or
                                      self._plan and any(i.device != "cpu" for i in self._plan.options)):
            raise ValueError("Startup preference requires a flexible machine grant.")
        width = self._group._host._width(workload)
        if self._plan is None:
            if (minimum or slots) > width or (machine and ((minimum or slots) > machine.limits.slots
                                                         or size > machine.limits.memory_bytes)):
                raise ValueError("Request cannot fit this host.")
        elif (minimum is not None or slots != 1 or size or disk or files or
              not any(i.resources.slots <= width and not i.resources.exceeds(self._group.limits)
                      and (not machine or machine._fits(i.resources)) for i in self._plan.options)):
            raise ValueError("Incompatible resource plan.")

    def submit(self, key, payload, *, slots=1, memory_bytes=0, min_slots=None, start_wait=0.,
               workload="foreground", timeout=None, result_reserve_bytes=None, disk_bytes=0, files=0):
        """Commit a stable key and immutable input. The first poll can dispatch the job."""
        return self._submit(((key, payload),), False, "submit", slots, memory_bytes, min_slots,
                            start_wait, workload, timeout, result_reserve_bytes, disk_bytes, files)[0]

    def submit_many(self, items, *, seal=False, slots=1, memory_bytes=0, min_slots=None,
                    start_wait=0., workload="foreground", timeout=None, result_reserve_bytes=None,
                    disk_bytes=0, files=0):
        """Commit (key, bytes) pairs and optional end of input in one transaction."""
        self._open()
        if type(seal) is not bool:
            raise ValueError("Expected a boolean seal flag.")
        return self._submit(_bounded(items, self._config["capacity"]), seal, "submit_many", slots,
                            memory_bytes, min_slots, start_wait, workload, timeout, result_reserve_bytes,
                            disk_bytes, files)

    def acknowledge_and_submit(self, batch, items, *, seal=False, slots=1, memory_bytes=0, min_slots=None,
                               start_wait=0., workload="foreground", timeout=None, result_reserve_bytes=None,
                               disk_bytes=0, files=0):
        """Commit the current delivery and the next bounded input together, or neither."""
        self._open()
        if type(seal) is not bool:
            raise ValueError("Expected a boolean seal flag.")
        rows = _bounded(items, self._config["capacity"])
        if self._processor is not None:
            raise RuntimeError("The background processor owns the delivery.")
        if batch is None or batch is not self._batch:
            raise ValueError("Expected the current delivery.")
        return self._submit(rows, seal, "refill", slots, memory_bytes, min_slots, start_wait,
                            workload, timeout, result_reserve_bytes, disk_bytes, files, batch=batch)

    def _submit(self, items, seal, action, slots, memory_bytes, min_slots, start_wait, workload,
                timeout, result_reserve_bytes, disk_bytes, files, *, batch=None):
        self._open()
        # The key describes the owner's request, independent of the current machine.
        # Only a new job needs a live grant. An acknowledged ID may outlive that host.
        automatic = result_reserve_bytes is None
        options = dict(slots=slots, memory_bytes=memory_bytes, min_slots=min_slots, start_wait=start_wait,
                       workload=workload, timeout=timeout, result_reserve_bytes=(
                           self._config["receipt_bytes"] if automatic else result_reserve_bytes))
        # Keep the canonical v1 request digest for jobs without scratch files.
        if type(disk_bytes) is not int or type(files) is not int or disk_bytes or files:
            options.update(disk_bytes=disk_bytes, files=files)
        self._validate(options, automatic, admission=False)
        accepted = self._log.submit_many(items, options, seal, action, automatic, self._validate,
                                         delivery=self._delivery if batch is not None else None)
        if batch is not None:
            self._forget_delivery()
        for key, index, size in accepted:
            if size is not None:
                self._remember(key, options, size)
                self._count += 1
        self._sealed = self._sealed or seal
        if self.done:
            _retire_probes(self._inner._queue)
        return tuple(index for _, index, _ in accepted)

    def _remember(self, key, options, size):
        # Only the host callback requires contiguous bytes. Preserve the
        # canonical request and charge large inputs at admission, not on open.
        amount = size if size > _INLINE else 0
        if amount > self._input_limit:
            self._oversize[key] = amount
        else:
            self._pending[key] = options, amount

    def seal(self):
        self._open()
        if not self._sealed:
            with self._log.transaction("seal") as head:
                head["sealed"] = True
            self._sealed = True
            if self.done:
                _retire_probes(self._inner._queue)

    def inspect(self, key):
        self._open()
        if key in self._interrupted:
            return self._interrupted[key]
        with self._log.transaction():
            return self._log.metadata(key, group=self._group).entry()

    def recovery_status(self):
        """Report the opening scan and current large inputs blocked before claim, without disk I/O."""
        self._open()
        return replace(self._recovery, blocked_inputs=len(self._oversize),
                       required_input_bytes=max(self._oversize.values(), default=0),
                       input_limit_bytes=self._input_limit)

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
            info = self._log.metadata(key).info
            self._validate(info["options"], info.get("automatic_reserve"))
        self._remember(key, *self._log.retry(key, attempt))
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
        self._oversize.pop(key, None)
        self._interrupted.pop(key, None)
        self._mark_ready(key)
        return True

    def _run(self, ctx, key):
        ctx.checkpoint()
        job = self._log.claim(key)
        if job is None:
            return b""
        try:
            ctx.checkpoint()
        except CancelledError:
            # Stop may arrive during the SQLite commit. Only here can we
            # prove that no host code has observed the claimed input.
            self._log.retry(key, job.info["attempt"], unstarted=True)
            raise
        value = self._work(ctx, key, job.payload)
        try:
            ctx.checkpoint()
            receipt = value if self._store is None else self._store(ctx, key, value)
        finally:
            del value
        ctx.checkpoint()
        if type(receipt) is not bytes or len(receipt) > min(
                self._receipt_limit, job.info["options"]["result_reserve_bytes"]):
            raise ValueError("Receipt exceeds the live delivery budget or is not bytes.")
        self._log.finish(key, "succeeded", receipt=receipt, attempt=job.info["attempt"])
        return b""

    def _mark_ready(self, key):
        with self._log.transaction():
            job = self._log.metadata(key)
            now = monotonic()
            if self._last_ready is not None:
                self._gap = .75 * self._gap + .25 * (now - self._last_ready)
            self._last_ready = now
            self._ready[key] = (job.position, now)

    def _advance(self):
        while self._pending and self._inner.available:
            key = next(iter(self._pending))
            saved, size = self._pending[key]
            options = dict(saved, result_reserve_bytes=0)
            if self._plan is None:
                options["memory_bytes"] = max(size, options["memory_bytes"])
            elif size:
                options["input_bytes"] = size
            if "disk_bytes" in options:
                from ..resources import Resources
                options["request"] = Resources(options.pop("slots"), options.pop("memory_bytes"),
                                               options.pop("disk_bytes"), options.pop("files"))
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

    def _select(self, flush, adaptive=None):
        if not self._ready:
            return None
        keys = sorted(self._ready, key=lambda k: self._ready[k][0])
        limit = self._config["batch_size"]
        timeout = self._config["batch_timeout"]
        budget = min(self._config["result_bytes"], self._group.limits.memory_bytes)
        if adaptive is not None:
            window = min(adaptive, max(.002, 4 * self._log._commit_seconds, 1.25 * self._gap))
            if self._group.machine and self._group.machine._contention()[1]:
                # Ready receipts are still on disk. Coalesce under shared
                # pressure without holding a grant or delaying new dispatch.
                window = adaptive
            timeout = window if timeout is None else min(window, timeout)
            flush = flush or not (self._live or self._pending) or self._inner.resources().blocked_by in (
                "memory_bytes", "results")
        expired = timeout is not None and monotonic() - min(v[1] for v in self._ready.values()) >= timeout
        if len(keys) < limit and not (flush or expired or self._sealed and not self._live and not self._pending):
            return None
        chosen = []
        with self._log.transaction():
            for key in keys[:limit]:
                size = self._log.receipt_size(key)
                if adaptive is not None and not chosen:
                    host, path = self._group._host, self._group._path
                    with host._lock:
                        room = host._capacity(path)
                        if room < size:
                            # Reclaim surplus only for the oldest receipt. The
                            # actual grant rechecks donor floors in _make_room.
                            room = min(size, host._critical_capacity(path))
                        budget = min(budget, max(0, room))
                budget -= size
                if budget < 0:
                    if not chosen:
                        return None
                    break
                chosen.append(key)
        return self._log.offer(chosen)

    def poll_adaptive(self, *, max_wait=.05):
        """Drive work without sleeping. Bound coalescing of ready receipts in seconds."""
        from ..resources.policy import _number
        _number(max_wait)
        return self._poll(False, adaptive=max_wait)

    def poll(self, *, flush=False):
        """Dispatch pending jobs, then redeliver the committed batch until acknowledged."""
        return self._poll(flush)

    def _poll(self, flush, *, idle=None, adaptive=None):
        self._open()
        if type(flush) is not bool:
            raise ValueError("Expected a boolean flush flag.")
        self._advance()
        if self._batch is not None:
            return self._batch
        if self._delivery is None:
            if self._oversize and not self._live and not self._pending:
                if not self._ready:
                    raise DeliveryBudgetError("Pending input exceeds the current execution budget.")
                flush = True
            spare = idle is not None and bool(self._ready) and _idle(self._group, idle)
            self._delivery = self._select(flush or spare, adaptive)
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
        self._forget_delivery()
        if self.done:
            _retire_probes(self._inner._queue)

    def _forget_delivery(self):
        for key in self._delivery["keys"]:
            del self._ready[key]
        self._delivery = None
        self._count -= len(self._batch)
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
