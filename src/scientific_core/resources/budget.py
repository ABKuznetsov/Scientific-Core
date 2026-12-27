"""One admission boundary for hierarchical, cooperative resource accounting."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from math import isfinite
from threading import Condition
from time import monotonic
from weakref import WeakKeyDictionary, WeakSet

from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..transport.disk import TemporaryDiskBudget, _task_io
from ..transport.limits import TransferBudget
from ..transport.memory import MemoryBudget


@dataclass(frozen=True, slots=True)
class Resources:
    slots: int = 0
    memory_bytes: int = 0
    disk_bytes: int = 0
    files: int = 0
    transfers: int = 0
    transfer_bytes: int = 0
    units: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in self._values()):
            raise ValueError("Resource quantities must be nonnegative integers.")
        if type(self.units) is not tuple:
            raise TypeError("Expected immutable named resource pairs.")
        for pair in self.units:
            if type(pair) is not tuple or len(pair) != 2 or type(pair[1]) is not int or pair[1] < 1:
                raise ValueError("Expected a resource identifier and a positive quantity.")
            _check_identifier(pair[0], "Resource")
        if len(dict(self.units)) != len(self.units):
            raise ValueError("Duplicate named resource.")
        if self.units:
            object.__setattr__(self, "units", tuple(sorted(self.units)))

    def _values(self):
        return self.slots, self.memory_bytes, self.disk_bytes, self.files, self.transfers, self.transfer_bytes

    def _change(self, other, sign):
        if self is _EMPTY and sign == 1:
            return other
        if sign == -1 and self == other:
            return _EMPTY
        units = dict(self.units)
        for key, n in other.units:
            units[key] = units.get(key, 0) + sign * n
        return Resources(*(n + sign * m for n, m in zip(self._values(), other._values())),
                         tuple((k, v) for k, v in units.items() if v))

    def exceeds(self, limit):
        """First dimension that exceeds a hard limit, or None."""
        for name, used, cap in zip(_FIELDS, self._values(), limit._values()):
            if used > cap:
                return name
        if self.units:
            caps = dict(limit.units)
            if any(n > caps.get(key, 0) for key, n in self.units):
                return "units"
        return None


_FIELDS = ("slots", "memory_bytes", "disk_bytes", "files", "transfers", "transfer_bytes")
_EMPTY = Resources()


class ResourceBusy(BufferError):
    """Retry after the current holder exits or a policy limit changes."""
    def __init__(self, resource):
        self.resource = resource
        super().__init__(f"Insufficient available capacity ({resource}).")


class AdmissionTimeout(ResourceBusy):
    """The owner call exhausted its admission deadline before invoking work."""
    def __init__(self):
        super().__init__("admission_timeout")


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    used: Resources
    grants: int
    releases: int
    blocked: int
    slot_limit: int
    reason: str
    cached_bytes: int = 0
    retained_bytes: int = 0
    history_bytes: int = 0
    reclaimed_buffer_bytes: int = 0


@dataclass(frozen=True, slots=True)
class QueueUsage:
    """Local contention only. A waiting turn holds no CPU, RAM or storage."""
    waiting: int
    memory_waiters: int
    disk_waiters: int
    slot_waiters: int
    handoffs: int
    expired: int
    oldest_seconds: float


@dataclass(slots=True)
class _Turn:
    owner: int
    request: Resources
    reason: str
    since: float
    touched: float


class _ResultCharge:
    """A proposal can move bytes out of its group while keeping the host reservation."""

    def __init__(self, group, size):
        self.group = group
        self.size = size
        self.closed = False

    def adjust(self, delta):
        # Caller holds the host lock. The host and MemoryBudget already own these bytes.
        self.size += delta
        for node in self.group._path:
            node._retained += delta

    def close(self):
        with self.group._host._lock:
            self.closed = True
            self.group._results(-self.size)
            self.size = 0


def _validate(request, limit):
    if type(request) is not Resources:
        raise TypeError("Expected Resources.")
    reason = request.exceeds(limit)
    if reason:
        raise ValueError(f"Request exceeds the parent limit ({reason}).")


class ResourceHost:
    """A local ledger with automatic machine admission unless machine=None."""
    @classmethod
    def local(cls, limits=None, **options):
        """Bound a new shared host by local CPU hints and an optional application ceiling."""
        from .hardware import discover
        cpu = discover().devices[0]
        width = cpu.usable_cores or cpu.logical_cores or 1
        if limits is None and options.get("machine", "auto") is not None:
            from .machine import MachineBudget
            machine = options.get("machine", "auto")
            if type(machine) is str and machine == "auto":
                machine = options["machine"] = MachineBudget.default()
            if type(machine) is not MachineBudget:
                raise TypeError("Expected a machine budget.")
            limits = machine.limits
        if limits is None:
            limits = Resources(width)
        elif type(limits) is Resources:
            limits = replace(limits, slots=min(width, limits.slots))
        return cls(limits, **options)

    def __init__(self, limits, *, memory=None, disk=None, transfers=None, policy=None, interactive_slots=0,
                 storage_budget=None, recording_io_slots=2, machine="auto"):
        from .machine import MachineBudget
        from .policy import Controller
        from .recording_memory import _SourcePool
        from .recording_queues import _RecordingQueues
        from .storage import PersistentStorageBudget
        if storage_budget is not None and type(storage_budget) is not PersistentStorageBudget:
            raise TypeError("Expected a persistent storage budget.")
        self._storage_budget = storage_budget
        if type(limits) is not Resources or limits.slots < 1:
            raise ValueError("Expected Resources with at least one slot.")
        if type(machine) is str and machine == "auto":
            machine = MachineBudget.default()
        if machine is not None:
            if type(machine) is not MachineBudget:
                raise TypeError("Expected a machine budget.")
            if not machine._automatic:
                _validate(limits, machine.limits)
        self._machine = machine
        if type(interactive_slots) is not int or not 0 <= interactive_slots < limits.slots:
            raise ValueError("Invalid interactive reserve.")
        if transfers is not None and type(transfers) is not TransferBudget:
            raise TypeError("Expected TransferBudget.")
        if disk is None and transfers is not None:
            disk = transfers.disk_budget
        if memory is None:
            memory = MemoryBudget(limits.memory_bytes)
        if disk is None:
            disk = TemporaryDiskBudget(limits.disk_bytes, max_files=limits.files)
        if type(memory) is not MemoryBudget or type(disk) is not TemporaryDiskBudget:
            raise TypeError("Expected host memory and disk budgets.")
        if transfers is None and limits.transfers:
            transfers = TransferBudget(limits.transfers, limits.transfer_bytes, disk_budget=disk)
        if (limits.memory_bytes > memory.limit or limits.disk_bytes > disk.limit or
                (disk.usage().max_files is not None and limits.files > disk.usage().max_files) or
                (limits.transfer_bytes and not limits.transfers) or
                (transfers is not None and (limits.transfers > transfers.max_active or
                                            limits.transfer_bytes > transfers.max_bytes or
                                            transfers.disk_budget not in (None, disk)))):
            raise ValueError("Host limits exceed or conflict with the transport budgets.")
        self._limits, self._memory, self._disk, self._transfers = limits, memory, disk, transfers
        self._lock = memory._lock
        # A poll-driven client can disappear without closing its queue. Never
        # keep it alive or let it hold an idle handoff indefinitely.
        self._queue_turns = WeakKeyDictionary()
        self._handoffs = self._expired_turns = 0
        self._cpu_change = Condition(self._lock)
        self._returns = {}
        self._controller = Controller(limits.slots, policy)
        self._recordings = _RecordingQueues(recording_io_slots, self._controller)
        self._source_buffers = _SourcePool()
        self._interactive = interactive_slots
        self._interactions = {}
        self._stream_rates = {}
        self._stream_condition = Condition(self._lock)
        self._stream_start = None
        self._active_interactive = 0
        self._used = _EMPTY
        self._retained = 0
        self._history_bytes = 0
        self._caches = WeakSet()
        self._disk_readers = WeakSet()
        self._grants = self._releases = self._blocked = 0

    @property
    def limits(self):
        return self._limits

    @property
    def machine(self):
        """Optional cross-process execution budget, separate from the local ledger."""
        return self._machine

    @property
    def memory(self):
        return self._memory

    @property
    def disk(self):
        return self._disk

    @property
    def storage_budget(self):
        """Shared persistent quota, separate from temporary disk grants."""
        return self._storage_budget

    @property
    def transfers(self):
        return self._transfers

    def sample(self, provider):
        """Sample local telemetry once. Host callbacks run outside accounting locks."""
        decision = self._controller.sample(provider)
        # A recovered I/O slot can be used before the slow writer exits.
        with self._recordings.lock:
            self._recordings.wake_writer()
        if self._controller.pressure() == "memory":
            self._trim_idle()
        return decision

    @property
    def acoustic(self):
        """Last local acoustic decision. The shared one is in machine.usage().acoustic."""
        return self._controller.acoustic()

    def _trim_idle(self):
        with self._lock:
            for cache in tuple(self._caches):
                while cache._cache:
                    cache._evict_oldest()
            readers = tuple(self._disk_readers)
        for reader in readers:
            reader.trim_mappings()

    @contextmanager
    def interaction(self, slots=1, *, stream_hz=30):
        """Protect a gesture and cap background chain starts across this host. None disables the cap."""
        if type(slots) is not int or not 1 <= slots <= self.limits.slots:
            raise ValueError("Invalid interactive reservation.")
        if stream_hz is not None and (type(stream_hz) not in (int,float) or
                                      not 0 < stream_hz or not isfinite(stream_hz)):
            raise ValueError("Expected a positive finite background stream rate or None.")
        token = object()
        with self._lock:
            self._interactions[token] = slots
            if stream_hz is not None:
                self._stream_rates[token] = stream_hz
        try:
            yield
        finally:
            with self._lock:
                del self._interactions[token]
                self._stream_rates.pop(token, None)
                if not self._stream_rates:
                    self._stream_start = None
                self._stream_condition.notify_all()

    def _pace_stream(self, check):
        """Wait before pinning any generation. Never invoke user code under the ledger lock."""
        job = _task_io.get()
        if job is None or job.host is not self or job.workload not in ("background","batch","maintenance"):
            return
        while True:
            check()
            with self._stream_condition:
                if not self._stream_rates:
                    return
                now = monotonic()
                period = 1/min(self._stream_rates.values())
                if self._stream_start is None or now-self._stream_start >= period:
                    self._stream_start = now
                    return
                self._stream_condition.wait(min(.02, period-(now-self._stream_start)))

    def _width(self, workload):
        cap = self._controller.limit
        return cap if workload == "interactive" else max(1, cap - self._interactive)

    def _slot_limit(self, decision, workload):
        if workload in (None, "interactive"):
            return decision.slots
        reserve = max(self._interactive, max(self._interactions.values(), default=0))
        # Admission compares total usage against this limit. Active interactive
        # grants already occupy the protected slots, so count them only once.
        background = max(1, decision.slots - reserve)
        return min(decision.slots, background + self._active_interactive)

    def usage(self):
        with self._lock:
            decision = self._controller.current()
            return ResourceUsage(self._used, self._grants, self._releases, self._blocked,
                                 decision.slots, decision.reason,
                                 sum(c._cached_size for c in self._caches), self._retained, self._history_bytes,
                                 self._source_buffers.reclaimed)

    def recording_usage(self):
        """Snapshot shared recorder demand and publication concurrency without scanning files."""
        return self._recordings.usage()

    def _expire_turns(self, now):
        for queue, turn in tuple(self._queue_turns.items()):
            if now - turn.touched >= .1:
                del self._queue_turns[queue]
                self._expired_turns += 1

    def queue_usage(self):
        """Snapshot fair turns across the independent managers of this host."""
        with self._lock:
            now = monotonic()
            self._expire_turns(now)
            turns = tuple(self._queue_turns.values())
            return QueueUsage(len(turns), sum(t.reason == "memory_bytes" for t in turns),
                              sum(t.reason in ("disk_bytes", "files") for t in turns),
                              sum(t.reason == "slots" for t in turns), self._handoffs,
                              self._expired_turns, max((now - t.since for t in turns), default=0.))

    def _withdraw(self, queue, admission=None):
        with self._lock:
            turn = self._queue_turns.get(queue)
            if turn is not None and (admission is None or turn.owner == id(admission)):
                del self._queue_turns[queue]

    def _wait_turn(self, queue, admission, request, reason):
        # Called under the host lock. Do not register a queue waiting on its
        # own workers, results or private limit. Only shared pressure matters.
        if reason not in ("slots", "memory_bytes", "disk_bytes", "files"):
            return
        group = admission.group
        need = getattr(request, reason)
        local = getattr(group._used, reason) + (group._retained if reason == "memory_bytes" else 0)
        if not need or local + need > getattr(group.limits, reason):
            return
        now = monotonic()
        turn = self._queue_turns.get(queue)
        if turn is None:
            self._queue_turns[queue] = _Turn(id(admission), request, reason, now, now)
        elif turn.owner == id(admission):
            turn.request, turn.reason, turn.touched = request, reason, now

    def _admit_queue(self, queue, admission, request):
        """Give older peers the next overlapping grant. Never sleep under a ledger lock."""
        group, workload = admission.group, admission.workload
        if queue is None:
            return self._admit(group, request, workload)
        with self._lock:
            if self._queue_turns:
                self._expire_turns(monotonic())
                if workload not in ("acquisition", "interactive"):
                    for peer, turn in self._queue_turns.items():
                        if peer is queue:
                            break
                        key = turn.reason
                        demand = getattr(request, key)
                        if not demand:
                            continue
                        used = getattr(self._used, key) + (self._retained if key == "memory_bytes" else 0)
                        room = getattr(self.limits, key) - used
                        if demand <= room < demand + getattr(turn.request, key):
                            self._wait_turn(queue, admission, request, key)
                            self._deny("queue_turn")
            try:
                decision = self._admit(group, request, workload)
            except ResourceBusy as error:
                self._wait_turn(queue, admission, request, error.resource)
                raise
            if self._queue_turns.pop(queue, None) is not None:
                self._handoffs += 1
            return decision

    def _capacity(self, path):
        """Bytes still admissible after reclaiming idle data, under the memory lock."""
        return min(self.memory.limit - self.memory._reserved,
                   *(n.limits.memory_bytes - n._used.memory_bytes - n._retained for n in (self, *path)))

    def _critical_capacity(self, path):
        """Estimate only. A grant must recheck donors under the same host lock."""
        if self._source_buffers.members:
            return self._source_buffers.potential(self, path)
        return self._capacity(path)

    def _make_room(self, path, size, purpose):
        """Hold the memory lock through this context and the matching admission."""
        if size <= self._capacity(path):
            return nullcontext(True)
        if not self._source_buffers.members:
            return nullcontext(False)
        return self._source_buffers.reclaim(self, path, size, purpose)

    def _admit(self, group, request, workload):
        # Reserve, resize, optional rendering, and background work must not
        # shrink acquisition queues. Only real grants take their surplus.
        if not request.memory_bytes or workload not in ("acquisition", "persistence", "foreground"):
            return self._change(group, request, workload=workload)
        with self._lock:
            if not self._source_buffers.members:
                return self._change(group, request, workload=workload)
            with self._make_room(group._path, request.memory_bytes, workload) as ready:
                if not ready:
                    return self._deny("memory_bytes")
                return self._change(group, request, workload=workload)

    @staticmethod
    def _free_bytes(node):
        """One branch's unused quota before cache eviction. Caller holds the memory lock."""
        cached = sum(c._cached_size for c in node._caches)
        return node.limits.memory_bytes - node._used.memory_bytes - node._retained - cached

    def _trim(self, path, updated, use):
        # Reclaim inside the narrowest quota first. Avoid evicting an unrelated sibling.
        if not self._caches:
            return
        for node in (*reversed(path), self):
            stores = tuple(node._caches)
            excess = (sum(c._cached_size for c in stores) + updated.get(node, use).memory_bytes
                      + node._retained - node.limits.memory_bytes)
            for cache in stores:
                while excess > 0 and cache._cache:
                    excess -= cache._evict_oldest()
                if excess <= 0:
                    break

    @contextmanager
    def _locked(self, disk_change, transfer_change):
        # One lock order throughout. No network, file I/O or client callback here.
        transfer = self.transfers
        with (self._lock, self.disk._lock if disk_change else nullcontext(),
              transfer._condition if transfer and transfer_change else nullcontext()):
            yield

    def _change(self, target, request, *, source=None, previous=_EMPTY, workload=None, returning=None):
        """Validate the entire delta before touching counters or evicting any cache."""
        _, ram, size, files, count, volume = (a - b for a, b in zip(request._values(), previous._values()))
        locks = self._locked(size or files, count or volume) if size or files or count or volume else self._lock
        with locks:
            if target is not None and target._stopped:
                raise ScopeClosed("Resource group closed.")
            old_path = source._path if source else ()
            path = target._path if target else ()
            decision = None
            use = self._used
            if source is not None:
                use = use._change(previous, -1)
            if target is not None:
                use = use._change(request, 1)
                if reason := use.exceeds(self.limits):
                    return self._deny(reason)
                if request.slots > previous.slots:
                    decision = self._controller.current()
                    cap = self._slot_limit(decision, workload)
                    if use.slots > cap:
                        return self._deny("policy")
                    # Preserve room for eligible continuations ahead of fresh compute.
                    for waiter, minimum in self._returns.items():
                        if waiter is returning:
                            break
                        if workload == "interactive" and waiter.workload != "interactive":
                            continue
                        ceiling = self._slot_limit(decision, waiter.workload)
                        if minimum <= ceiling and use.slots + minimum > ceiling:
                            return self._deny("resuming")
            # A single active branch shares the same immutable ledger value
            # with its ancestors. Compute identical changes only once.
            updated = {}
            moving = source is not None and target is not None
            nodes = dict.fromkeys((*old_path, *path)) if moving else old_path or path
            for node in nodes:
                value = node._used
                if value is self._used and not moving:
                    value = use
                else:
                    if node in old_path:
                        value = value._change(previous, -1)
                    if node in path:
                        value = value._change(request, 1)
                if node in path and node.limits is not self.limits:
                    if reason := value.exceeds(node.limits):
                        return self._deny(reason)
                updated[node] = value
            transfer = self.transfers
            if size > 0 or files > 0:
                disk = self.disk.usage()
                if size > disk.available:
                    return self._deny("disk_bytes")
                if disk.max_files is not None and files > disk.max_files - disk.active_files:
                    return self._deny("files")
            if transfer and (count > 0 or volume > 0):
                busy = transfer.usage()
                if count + busy.active > transfer.max_active:
                    return self._deny("transfers")
                if volume + busy.reserved_bytes > transfer.max_bytes:
                    return self._deny("transfer_bytes")
            if target is not None and (ram > 0 or moving):
                if (use.memory_bytes + self._retained > self.limits.memory_bytes
                        or ram > self.memory.limit - self.memory._reserved
                        or any(updated[n].memory_bytes + n._retained > n.limits.memory_bytes for n in path)):
                    return self._deny("memory_bytes")
                self._trim(path, updated, use)
            if ram > 0:
                self.memory._try_acquire(ram)  # preflight above, under the same lock
            if ram < 0:
                self.memory._release(-ram)
            if files or size:
                self.disk._adjust(size, files)
            if transfer and (count or volume):
                transfer._adjust(count, volume)
            for node, value in updated.items():
                node._used = value
            self._used = use
            if workload == "interactive":
                self._active_interactive += request.slots - previous.slots
            self._grants += int(source is None)
            self._releases += int(target is None)
            if self._returns and previous.slots > request.slots:
                self._cpu_change.notify_all()
            return decision

    def _deny(self, reason):
        self._blocked += 1
        raise ResourceBusy(reason)


class ResourceGroup:
    """A session, workflow or queue under an application lifetime."""
    def __init__(self, host, scope, limits, parent=None, *, storage_budget=None):
        from .execution import OwnerCalls
        self._storage_budget = parent._storage_budget if parent else storage_budget or host.storage_budget
        self._host, self._scope, self._limits = host, scope, limits
        self._path = (self,) if parent is None else (*parent._path, self)
        self._manual = set()
        self._caches = WeakSet()
        self._retained = 0
        self._used = _EMPTY
        self._stopped = False
        self._calls = scope.own(OwnerCalls(), drain=True)
        scope.on_stop(self._stop)
        scope.defer(self._release)

    @property
    def limits(self):
        return self._limits

    @property
    def used(self):
        with self._host._lock:
            return self._used

    @property
    def machine(self):
        """Shared machine budget, or None for an explicitly isolated host."""
        return self._host.machine

    @property
    def pressure(self):
        """Current high-pressure signal, or None without a fresh warning. Never probes devices."""
        local = self._host._controller.pressure()
        shared = self._host.machine._pressure() if self._host.machine else None
        return "memory" if "memory" in (local, shared) else local or shared

    def frame_budget_ms(self, target_ms):
        """Time available for the next frame after the latest local GC allowance."""
        return self._host._controller.frame_budget_ms(target_ms)

    def frame_pacer(self, *, refresh_hz=60, min_fps=30, max_in_flight=3):
        """One session-owned component. Protect an interactive slot during motion."""
        from .frames import FramePacer
        with self._scope._guard():
            pacer = FramePacer(refresh_hz=refresh_hz, min_fps=min_fps, max_in_flight=max_in_flight)
            pacer._host = self._host
            self._scope.on_stop(pacer.close)
            return pacer

    @property
    def cached_bytes(self):
        with self._host._lock:
            return sum(c._cached_size for c in self._caches)

    @property
    def retained_bytes(self):
        with self._host._lock:
            return self._retained

    def memory_status(self):
        """Local branch charges and headroom before/after idle eviction, in bytes."""
        host = self._host
        with host._lock:
            memory = host.memory.usage()
            available = host._capacity(self._path)
            free = memory.available - memory.cached
            for node in (*self._path, host):
                free = min(free, host._free_bytes(node))
            return dict(limit_bytes=self.limits.memory_bytes, working_bytes=self._used.memory_bytes,
                        retained_bytes=self._retained, cached_bytes=self.cached_bytes,
                        free_bytes=free, available_bytes=available)

    def _own_result(self, scope, size, *, transfer=False):
        """Keep a result charged until the owning view closes, without a gap on handoff."""
        if not size:
            return

        charge = _ResultCharge(self, size)

        with scope._guard(), self._host._lock:
            with self._host._make_room(self._path, 0 if transfer else size, "result") as ready:
                if not ready:
                    raise MemoryError("Result exceeds available group memory.")
                scope.defer(charge.close)
                if not transfer:
                    self._results(size)
            return charge

    def _results(self, delta):
        """Called only by the queue owner under the host lock, after checking capacity."""
        if not delta:
            return
        host = self._host
        for node in (*self._path, host):
            node._retained += delta
        if delta > 0:
            host._trim(self._path, {n: n._used for n in self._path}, host._used)
            host.memory._try_acquire(delta)
        else:
            host.memory._release(-delta)

    def child(self, limits=None):
        limits = self._limits if limits is None else limits
        _validate(limits, self.limits)
        with self._scope._guard():
            return ResourceGroup(self._host, self._scope.child(), limits, self)

    def reserve(self, request):
        """A non-blocking host reservation. Close or transfer it explicitly."""
        _validate(request, self.limits)
        if _task_io.get() is not None:
            raise RuntimeError("Managed work must subdivide its existing grant.")
        with self._scope._guard(), self._host._lock:
            handle = Reservation(self, request)
            self._host._change(self, request)
            self._manual.add(handle)
            return handle

    def run(self, work, *, request, timeout=None, cancelled=None, workload="foreground", min_slots=None,
            admission_timeout=0.):
        """Request once or keep a bounded turn. The work timeout starts after admission."""
        from .execution import Admission
        from .policy import _number
        _number(admission_timeout)
        _validate(request, self.limits)
        if not callable(work) or (cancelled is not None and not callable(cancelled)):
            raise TypeError("Expected a callable operation and optional stop predicate.")
        if _task_io.get() is not None:
            raise RuntimeError("Nested operations must use run_child.")
        if min_slots is not None and (type(min_slots) is not int or not 1 <= min_slots <= request.slots):
            raise ValueError("Invalid minimum execution width.")
        if not 1 <= (min_slots or request.slots) <= self._host._width(workload):
            raise ValueError("Invalid execution width.")
        admission = Admission(self, request, workload, None, min_slots)
        return self._calls.run(admission, work, timeout, cancelled, admission_timeout)

    def recover_project_file(self, path, target, *, expected_id, memory_bytes, backup=None,
                             inline_limit=None, catalog_limit=None, storage_timeout=0.,
                             admission_timeout=0., cancelled=None):
        """Restore or confirm a pinned portable snapshot under this group's RAM and storage budgets."""
        from ..sdk import Application
        if type(memory_bytes) is not int or memory_bytes < 384:
            raise ValueError("Streaming recovery needs at least 384 bytes of working memory.")

        def recover(ctx):
            ctx.checkpoint()
            return Application.restore_project_file(
                path, target, expected_id=expected_id, backup=backup, resume=True,
                storage_budget=self.storage_budget, storage_timeout=storage_timeout,
                inline_limit=inline_limit, catalog_limit=catalog_limit)

        return self.run(recover, request=Resources(1, memory_bytes), workload="persistence",
                        admission_timeout=admission_timeout, cancelled=cancelled)

    def run_blocks(self, count, compute, accept, *, request, transfer=None, start=0, block_size=None,
                   max_items=128, target_ms=4., workload="batch", min_slots=None,
                   admission_timeout=0., timeout=None, cancelled=None):
        """Run compute(ctx, first, stop) under one grant per half-open span.

        Optional transfer(ctx, first, stop, result) must return an owner-safe value.
        Synchronous accept(first, stop, value) runs after release. No implicit retries.
        Timeouts apply separately to each grant. Resume at an owner-confirmed start.
        """
        from .blocks import run_blocks
        return run_blocks(self, count, compute, accept, request, transfer, start, block_size, max_items,
                          target_ms, workload, min_slots, admission_timeout, timeout, cancelled)

    def drain_acquisition(self, consume, *, request, max_packets=8, quantum=.004,
                          admission_timeout=0., cancelled=None):
        """Consume ready packets under one grant. True confirms one, False stops immediately.

        The caller owns the source cursor. Never block for future input or remove
        a packet before acceptance. An exception leaves prior confirmations intact.
        """
        from time import perf_counter
        from .policy import _number
        _number(quantum, positive=True)
        if not callable(consume) or type(max_packets) is not int or max_packets < 1:
            raise ValueError("Expected a callable consumer and positive packet bound.")

        def drain(ctx):
            end = perf_counter() + quantum
            count = 0
            while count < max_packets:
                ctx.checkpoint()
                if count and perf_counter() >= end:
                    break
                accepted = consume(ctx)
                if type(accepted) is not bool:
                    raise TypeError("Expected a boolean packet acknowledgement.")
                if not accepted:
                    break
                count += 1
            return count

        return self.run(drain, request=request, admission_timeout=admission_timeout,
                        cancelled=cancelled, workload="acquisition")

    def project_readers(self, *, max_bytes=128 << 20):
        """Own a bounded pool of portable file indexes under this group."""
        from ..persistence.readers import ProjectReaders
        return self._scope.own(ProjectReaders(self, max_bytes))

    def queue(self, limits=None, *, history=(), result_policy="hold", max_outstanding="auto",
              max_results=256, result_bytes=None, result_size=None, **options):
        """Retain results until taken or discarded. Use 'evict' for disposable values."""
        from ..tasks import TaskManager
        with self._scope._guard():
            branch = self.child(limits)
            try:
                if branch.machine is not None:
                    branch.machine._attach_queue(branch._scope)
                if type(max_outstanding) is str and max_outstanding == "auto":
                    max_outstanding = max(256, branch.limits.slots)
                manager = TaskManager.from_history(history, max_active=branch.limits.slots,
                                                   resource_group=branch, result_policy=result_policy,
                                                   max_outstanding=max_outstanding, max_results=max_results,
                                                   result_bytes=result_bytes, result_size=result_size, **options)
                manager._lifetime = branch._scope
                return branch._scope.own(manager)
            except BaseException:
                branch.close()
                raise

    def adaptive_queue(self, profile, plan, *, limits=None, **options):
        """Learn concurrent job count for CPU variants with exact slot and working memory requests."""
        from .learning import _Learning
        manager = self.queue(limits, **options)
        try:
            manager._learning = _Learning(manager._group, profile, plan)
        except BaseException:
            manager.close()
            raise
        return manager

    def plan_batch(self, durations, *, slots=1, memory_bytes=0, max_workers=None, workload="foreground",
                   timings=(), fixed_seconds=0., tolerance=.05):
        """Choose the smallest competitive CPU ceiling. No resources are reserved."""
        from .hardware import _plan_batch
        if self._scope.closed:
            from ..lifecycle import ScopeClosed
            raise ScopeClosed("Resource group closed.")
        return _plan_batch(self, durations, slots, memory_bytes, max_workers, workload,
                           timings, fixed_seconds, tolerance)

    def task_stream(self, *, capacity=32, batch_size=8, receipt_bytes=4096, result_bytes=None,
                    batch_timeout=None, store=None, limits=None, plan=None, profile=None):
        """Bound independent jobs and deliver small receipts in acknowledged batches."""
        from ..tasks import TaskStream
        return TaskStream(self, capacity=capacity, batch_size=batch_size, receipt_bytes=receipt_bytes,
                          result_bytes=result_bytes, batch_timeout=batch_timeout, store=store,
                          limits=limits, plan=plan, profile=profile)

    def create_task_stream(self, directory, operation, work, *, capacity=32, batch_size=8,
                           receipt_bytes=4096, result_bytes=None, batch_timeout=None, store=None,
                           limits=None, plan=None, profile=None):
        """Create an exclusive local journal for independent jobs and result batches."""
        from ..tasks import DurableTaskStream
        with self._scope._guard():
            return DurableTaskStream(self, directory, operation, work, create=True, capacity=capacity,
                                     batch_size=batch_size, receipt_bytes=receipt_bytes, result_bytes=result_bytes,
                                     batch_timeout=batch_timeout, store=store, limits=limits, plan=plan, profile=profile)

    def open_task_stream(self, directory, operation, work, *, stream_id=None, store=None,
                         limits=None, plan=None, profile=None, verify_receipt=None):
        """Validate all jobs and receipts before admitting any work on the next poll."""
        from ..tasks import DurableTaskStream
        return DurableTaskStream(self, directory, operation, work, create=False, stream_id=stream_id,
                                 store=store, limits=limits, plan=plan, profile=profile,
                                 verify_receipt=verify_receipt)

    def preview(self):
        from ..tasks import LatestPreview
        with self._scope._guard():
            if not self.limits.slots:
                raise ValueError("A preview requires at least one slot.")
            branch = self.child()
            preview = LatestPreview(resource_group=branch)
            preview._lifetime = branch._scope
            return branch._scope.own(preview)

    def prepared_cache(self, max_bytes, *, authorize):
        from .prepared import PreparedCache
        with self._scope._guard():
            return PreparedCache(self, max_bytes, authorize)

    def buffer_pool(self, capacity, *, count=2):
        """Allocate a frame set on first write. Lend its bytes back after the last reader."""
        from ..data import BufferPool
        return BufferPool(capacity, count=count, resource_group=self, reclaim_idle=True)

    def data_cache(self, max_bytes):
        """Share sealed numeric input and derived representations within this group."""
        from ..data.shared import DataCache
        with self._scope._guard():
            return self._scope.own(DataCache(self, max_bytes))

    @property
    def storage_budget(self):
        """Persistent quota inherited by all descendants of this application group."""
        return self._storage_budget

    def recording(self, directory, stream_id, channels, capacity, *, create=False, format="f",
                  block_size=1024, max_batch=None, start=0, step=1, storage="memory",
                  retained_pages=4, max_generations=4, detail_stride=0, max_bytes=2**63-1,
                  commit=None, sink_id=None, archive_samples=None, archive_request=Resources(1),
                  segment_bytes=None, compression="auto", recovery="full", reserve_bytes=0,
                  compression_packets=64, max_pending_samples=None, max_pending_segments=None,
                  adaptive_backlog=False, ingress_packets=0, max_ingress_packets=None,
                  source_packets=0, min_source_packets=None, max_source_packets=None):
        """Create or recover a recording. Enable source buffering for capture before poll."""
        from ..data.recording import StreamRecording
        return StreamRecording(self, directory, stream_id, channels, capacity, create=create,
                               format=format, block_size=block_size, max_batch=max_batch,
                               start=start, step=step, storage=storage, retained_pages=retained_pages,
                               max_generations=max_generations, detail_stride=detail_stride,
                               max_bytes=max_bytes, commit=commit, sink_id=sink_id,
                               archive_samples=archive_samples, archive_request=archive_request,
                               segment_bytes=segment_bytes, compression=compression,
                               recovery=recovery, reserve_bytes=reserve_bytes,
                               compression_packets=compression_packets, max_pending_samples=max_pending_samples,
                               max_pending_segments=max_pending_segments, adaptive_backlog=adaptive_backlog,
                               ingress_packets=ingress_packets, max_ingress_packets=max_ingress_packets,
                               source_packets=source_packets, min_source_packets=min_source_packets,
                               max_source_packets=max_source_packets)

    def streaming_buffer(self, channels, capacity, *, format="f", block_size=1024, max_batch=None,
                         start=0, step=1, storage="memory", require_archive=False, detail_stride=0,
                         retained_pages=0, max_generations=4):
        """Allocate one bounded numeric ring with shared read leases and indexed windows."""
        from ..data.fifo import StreamingBuffer
        with self._scope._guard():
            return self._scope.own(StreamingBuffer(self, channels, capacity, format=format,
                                    block_size=block_size, max_batch=max_batch, start=start,
                                    step=step, storage=storage, require_archive=require_archive,
                                    detail_stride=detail_stride, retained_pages=retained_pages,
                                    max_generations=max_generations))

    def _cache_capacity(self, cache):
        """Idle bytes left on every branch, with the shared memory lock held."""
        limit = self._host.memory._cache_capacity(cache)
        for node in (*self._path, self._host):
            other = sum(c._cached_size for c in node._caches if c is not cache)
            limit = min(limit, node.limits.memory_bytes - node._used.memory_bytes - node._retained - other)
        return max(0, limit)

    def _register_cache(self, cache):
        """Only idle bytes belong here. Eviction must not wait on a reader or perform I/O."""
        with self._host._lock:
            if self._stopped:
                raise ScopeClosed("Resource group closed.")
            self._host.memory._attach(cache)
            for node in (*self._path, self._host):
                node._caches.add(cache)

    def disk_resolver(self, *, mmap_bytes=0, max_maps=16, max_block=1024**2,
                      max_total=1024**3, max_blocks=65536):
        """Own a sealed reader and charge each private file to this branch exactly once."""
        from ..transport.chunks import SealedDiskResolver
        with self._scope._guard():
            reader = SealedDiskResolver(self._host.disk, memory_budget=self._host.memory,
                                        mmap_bytes=mmap_bytes, max_maps=max_maps, max_block=max_block,
                                        max_total=max_total, max_blocks=max_blocks)
            reader._store.group = self
            reader._store.windows.bind(self)
            with self._host._lock:
                self._host._disk_readers.add(reader)
            return self._scope.own(reader)

    def _stop(self):
        self._calls.stop()
        with self._host._lock:
            self._stopped = True
            for cache in tuple(self._caches):
                cache.close()

    def _release(self):
        with self._host._lock:
            for handle in tuple(self._manual):
                handle.close()

    def close(self):
        self._scope.close()


class Reservation:
    """One owner at a time. Moves and resizes either commit in full or do nothing."""
    def __init__(self, group, request):
        self._group = group
        self._host = group._host
        self._request = request
        self._closed = False
        self._pins = 0

    def _open(self):
        if self._closed or self not in self._group._manual:
            raise ScopeClosed("Reservation closed.")

    @property
    def request(self):
        with self._host._lock:
            self._open()
            return self._request

    def resize(self, request):
        with self._host._lock:
            self._open()
            _validate(request, self._group.limits)
            if self._pins:
                raise ResourceBusy("pinned")
            self._host._change(self._group, request, source=self._group, previous=self._request)
            self._request = request

    def move(self, group):
        if type(group) is not ResourceGroup or group._host is not self._host:
            raise ValueError("Expected a group of the same host.")
        with group._scope._guard(), self._host._lock:
            self._open()
            if self._pins:
                raise ResourceBusy("pinned")
            _validate(self._request, group.limits)
            self._host._change(group, self._request, source=self._group, previous=self._request)
            self._group._manual.remove(self)
            self._group = group
            group._manual.add(self)

    def _release(self):
        if not self._pins and self in self._group._manual:
            self._group._manual.remove(self)
            self._host._change(None, _EMPTY, source=self._group, previous=self._request)

    def _pin_input(self, group):
        """One charge in a common ancestor, including while a consumer is queued."""
        with self._host._lock:
            self._open()
            if self._group not in group._path:
                raise ValueError("The input must be reserved by this queue or an ancestor.")
            size = self._request.memory_bytes
            if not size or self._request != Resources(memory_bytes=size):
                raise ValueError("Expected a memory-only input reservation.")
            self._pins += 1
            return self._group.limits.memory_bytes - size

    def _unpin_input(self):
        with self._host._lock:
            self._pins -= 1
            if self._closed:
                self._release()

    def close(self):
        with self._host._lock:
            self._closed = True
            self._release()

    def __enter__(self):
        with self._host._lock:
            self._open()
            self._pins += 1
            return self

    def __exit__(self, *exc):
        with self._host._lock:
            self._pins -= 1
            self.close()
