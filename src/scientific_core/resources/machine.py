"""Admission across trusted local schedulers. No daemon or process control."""
from contextlib import contextmanager, ExitStack
from collections import deque
from contextvars import Context
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import floor, isfinite
import os
from pathlib import Path
import stat
import sys
from threading import Lock, Thread
from time import perf_counter, perf_counter_ns
from weakref import ref

from .. import platform_resources
from . import _signals
from ..platform_storage import file_lock
from ..runtime.diagnostics import _phase
from .budget import Resources, ResourceBusy
from .acoustics import AcousticBudget, AcousticStatus, _step
from .hardware import _probe
from .guidance import SensorStatus, ThermalForecast, _advance, _anticipate, _forecast, _heat_cap
from .policy import Telemetry, _number, monotonic
from .telemetry import SystemTelemetry
from . import sustained
from .sustained import SustainedLoad


# Only the automatic budget samples faster during initial admission. These
# are polling limits, never timers or permission to grant unobserved slots.
_START_INTERVAL = .125
_START_WINDOW = 3.
_CONTENDED_INTERVAL = .025
_CONTENDED_WINDOW = .5
_MAX_PASSES = 3
_SERVICE_WINDOW = .050
_TURN_LIFETIME = 2.
# Unlabelled v1 clients keep their relative order within the ordinary lane.
_LANES = {"acquisition": 0, "interactive": 1, "persistence": 2}
_ORDINARY = 3


def _protected(hint, now):
    # Only for a reconciled, eligible ticket. Legacy turns without a vector
    # retain the old pass counter. The clock never grants a resource.
    return hint[2] >= _MAX_PASSES or (hint[3] is not None and now >= hint[0] + _SERVICE_WINDOW)


class MachineError(RuntimeError):
    """The common ledger is unavailable. Starting work without it is unsafe."""
    code = "resource.machine"


class MachineProfileConflict(MachineError, ValueError):
    """A live peer holds this directory under a different machine policy."""
    code = "resource.machine_profile"


@dataclass(frozen=True, slots=True)
class MachineUsage:
    used: Resources
    slot_limit: int
    reason: str
    waiting: int
    load: float | None
    on_battery: bool | None
    timestamp: float | None
    available_slots: int | None
    memory_pressure: float | None
    thermal_pressure: float | None
    low_power: bool | None
    available_memory_bytes: int | None = None
    acoustic: AcousticStatus | None = None
    sensors: SensorStatus | None = None
    forecast: ThermalForecast | None = None
    sustained: SustainedLoad | None = None
    parked: int = 0
    resuming: int = 0
    acquisition_waiting: int = 0
    startup_phase: str = "cold"


@dataclass(frozen=True, slots=True)
class MachineQueueUsage:
    """A reconciled snapshot of the shared grants and overlapping capacity deficits."""
    automatic: bool
    limits: Resources
    used: Resources
    slot_limit: int
    active: int
    parked: int
    resuming: int
    waiting: int
    dormant: int
    limited: int
    protected: int
    acquisition_waiting: int
    slot_waiters: int
    memory_waiters: int
    disk_waiters: int
    transfer_waiters: int
    unit_waiters: int
    unknown_waiters: int
    compute_waiting: int = 0
    compute_protected: int = 0
    service_seconds: float = _SERVICE_WINDOW


@dataclass(frozen=True, slots=True)
class MachineDecision:
    """Local record of a committed sample or admission, before the local host grant."""
    timestamp: float
    usage: MachineUsage
    requested_slots: int | None = None
    granted_slots: int | None = None
    blocked_by: str | None = None


def _preference(state):
    try:
        return AcousticBudget(**state.get("acoustic_budget", {}))
    except (TypeError, ValueError) as error:
        raise MachineError("Invalid shared acoustic preference.") from error


def _status(state):
    data = state.get("acoustic")
    if data is None:
        return None
    try:
        status = AcousticStatus(**data)
    except TypeError as error:
        raise MachineError("Invalid shared acoustic status.") from error
    # A previous-version writer may have sampled the machine since this observation.
    return status if status.timestamp == state["stamp"] else None


def _pack(value):
    return [*value._values(), [list(pair) for pair in value.units]]


def _unpack(raw):
    return Resources(*raw[:-1], units=tuple(map(tuple, raw[-1])))


def _default_directory():
    override = os.environ.get("SCIENTIFIC_CORE_UARM_DIR")
    if override is not None:
        path = Path(override)
        if not path.is_absolute():
            raise ValueError("SCIENTIFIC_CORE_UARM_DIR must be an absolute private directory.")
        return path
    home = Path.home()
    if sys.platform == "darwin":
        root = home / "Library" / "Application Support"
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        if not root.is_absolute():
            root = home / "AppData" / "Local"
    else:
        root = Path(os.environ.get("XDG_STATE_HOME", ""))
        if not root.is_absolute():
            root = home / ".local" / "state"
    return root / "scientific-core" / "uarm-v1"


@lru_cache(maxsize=1)
def _default_budget(pid, directory):
    # Keep one sampler per process. Affinity and cgroup restrictions apply to
    # local hosts, never to the identity of a machine-wide profile.
    width = _probe(os.cpu_count) or 1
    ram = _probe(platform_resources.physical_memory)
    limits = Resources(max(1, width - 1), max(1, ram * 3 // 4) if ram else 512 << 20)
    budget = MachineBudget(directory, limits)
    budget._automatic = True
    budget._profile.append("cpu-memory")
    return budget


class MachineBudget:
    """One private local directory and one common execution ceiling."""

    @classmethod
    def default(cls):
        """Return the current user's automatic CPU and working memory budget."""
        return _default_budget(os.getpid(), _default_directory())

    def __init__(self, directory, limits, *, reserve_slots=1, interval=1., recovery_samples=2,
                 max_age=10., provider=None):
        if type(limits) is not Resources or not limits.slots:
            raise ValueError("Expected a positive machine slot budget.")
        if type(reserve_slots) is not int or reserve_slots < 0:
            raise ValueError("Invalid system reserve.")
        if type(recovery_samples) is not int or recovery_samples < 1:
            raise ValueError("Invalid recovery count.")
        _number(interval)
        _number(max_age, positive=True)
        if interval >= max_age or provider is not None and not callable(provider):
            raise ValueError("Invalid sampling configuration.")
        self._limits = limits
        self._profile = [_pack(limits), reserve_slots, interval, recovery_samples, max_age]
        self._reserve, self._interval, self._recovery, self._age = self._profile[1:]
        self._automatic = False
        self._directory = Path(directory).absolute()
        self._pid = os.getpid()
        self._monitor = (SystemTelemetry(pmu=os.environ.get("SCIENTIFIC_CORE_UARM_PMU") == "1")
                         if provider is None else provider)
        self._sampling = Lock()
        self._transactions = Lock()
        self._queue_owners = set()
        self._lock_files = {}
        self._page_ref = None
        self._page_users = 0
        self._last = None
        self._probed = None
        self._pending_sample = False
        self._ramp_until = 0.
        self._contended_until = 0.
        self._signal = None
        self._width_hint = None
        self._queue_hint = None
        self._disk_hint = None
        self._compute_hint = None
        self._publish_seconds = 0.
        self._history = deque(maxlen=256)

    def history(self, *, limit=256):
        """Return at most 256 recent decisions of this instance, oldest first."""
        if os.getpid() != self._pid:
            raise RuntimeError("Create the machine budget inside each independent process.")
        if type(limit) is not int or limit < 0:
            raise ValueError("Expected a nonnegative history length.")
        with self._transactions:
            return tuple(self._history)[-limit:] if limit else ()

    def thermal_profiles(self):
        """Return the shared, bounded evidence for long-running CPU demand."""
        with self._ledger() as (state, _, _):
            return sustained._profiles(state.get("sustained_model", {"profiles": []}))

    def reset_thermal_model(self):
        """Forget learned responses for this machine without changing grants or preferences."""
        with self._ledger(reset_model=True) as (state, _, _):
            state.pop("sustained_model", None)

    @property
    def limits(self):
        return self._limits

    @property
    def acoustic_budget(self):
        """Shared preference in this local budget directory."""
        with self._ledger() as (state, _, _):
            return _preference(state)

    def set_acoustic_budget(self, budget):
        """Set a preference for every cooperating host. Existing work keeps its grant."""
        if type(budget) is not AcousticBudget:
            raise TypeError("Expected AcousticBudget.")
        with self._ledger() as (state, _, _):
            if _preference(state) != budget:
                state["acoustic_budget"] = asdict(budget)
                state.pop("acoustic", None)
                state.pop("guidance", None)
                state.get("sustained_model", {}).pop("live", None)
                state["good"] = 0
                width = state["available"] or self.limits.slots
                base = min(self.limits.slots, max(1, width - self._reserve))
                cap = budget._ceiling(base, state["battery"], state["low_power"])
                if cap < state["cap"]:
                    state.update(cap=cap, reason="acoustic_quiet")

    def _fits(self, request, minimum=None):
        return ((minimum or request.slots) <= self.limits.slots
                and request.memory_bytes <= self.limits.memory_bytes)

    def _ensure_directory(self):
        path = self._directory
        try:
            info = path.lstat()
        except FileNotFoundError:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = path.lstat()
        if self._automatic:
            if not stat.S_ISDIR(info.st_mode) or getattr(path, "is_junction", lambda: False)():
                raise MachineError("The automatic budget requires a private directory.")
            if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
                raise MachineError("The automatic budget directory must belong to this user and be private.")

    def _pressure(self):
        # Called from the local cache path. No filesystem access or new samples.
        signal = self._signal
        if signal is not None and 0 <= monotonic() - signal[0] <= self._age:
            return signal[1]

    def _contention(self):
        """Short-lived hints for scheduling only. Never authorize a grant from this snapshot."""
        hint = self._queue_hint
        if hint is None or not 0 <= monotonic() - hint[0] <= .05:
            return False, False, False
        return hint[1:]

    def _archive_width(self, write_seconds):
        """Bound local metadata work. This hint never authorizes a grant."""
        hint = self._disk_hint
        if hint is not None and 0 <= monotonic() - hint <= .25:
            return 4
        if self._pressure() == "io" or write_seconds >= .008:
            return 4
        if write_seconds >= .002 or self._contention()[1]:
            return 2
        return 1

    def _write_spacing(self, write_seconds):
        """Minimum gap after a successful partial ingress flush, in seconds."""
        now = monotonic()
        hint = self._compute_hint
        pending = hint is not None and 0 <= now - hint[0] <= _SERVICE_WINDOW
        disk = self._disk_hint is not None and 0 <= now - self._disk_hint <= .25
        if pending and now >= hint[1]:
            return min(.008, max(.004, write_seconds))
        if self._pressure() == "io" or (disk and write_seconds >= .008):
            return .004
        if pending or (disk and write_seconds >= .002):
            return min(.004, max(.001, .5 * write_seconds))
        return 0.

    def _recommended_slots(self, held, interactive):
        # A worker may consult only the last committed sample of its owner.
        hint = self._width_hint
        if hint is None or not 0 <= monotonic() - hint[0] <= self._age:
            return 1
        _, total, hard, soft = hint
        return max(1, min(held, held * (hard if interactive else soft) // max(total, held)))

    def _read_sample(self):
        try:
            value = Context().run(self._monitor)
            if type(value) is not Telemetry:
                raise TypeError("Expected Telemetry.")
            return value
        except Exception:
            return "provider_error"

    def _finish_probe(self):
        # Only publish a local observation. The next caller must still check
        # its timestamp and commit the shared decision under the normal gate.
        try:
            self._last = self._read_sample()
            self._pending_sample = True
        finally:
            self._sampling.release()

    def _sample(self, *, fresh_only=False, deferred=False):
        # Never call the host or a system adapter under a filesystem or resource lock.
        if not self._sampling.acquire(blocking=False):
            return None
        handed_off = False
        try:
            now = monotonic()
            interval = (_CONTENDED_INTERVAL if now < self._contended_until else
                        _START_INTERVAL if now < self._ramp_until else self._interval)
            if self._pending_sample:
                self._pending_sample = False
                return self._last
            if self._probed is None or now - self._probed >= interval:
                self._probed = now
                if deferred:
                    # No queue of readings, no timer and no join on a producer.
                    # The gate stays held until the sole in-flight read exits.
                    worker = Thread(target=self._finish_probe, daemon=True, name="uarm-telemetry")
                    with _phase("machine_probe_dispatch"):
                        try:
                            Context().run(worker.start)
                        except RuntimeError:
                            self._last = "provider_error"
                            return self._last
                        handed_off = True
                    return None
                with _phase("machine_probe"):
                    self._last = self._read_sample()
            elif fresh_only:
                return None
            return self._last
        finally:
            if not handed_off:
                self._sampling.release()

    def _initial(self):
        return dict(profile=self._profile, records=[], cap=1, reason="startup", good=0,
                    stamp=None, checked=None, load=None, battery=None, available=None,
                    memory=None, thermal=None, low_power=None)

    def _adjust(self, state, sample, used, now):
        from .learning import _observe
        checked, stamp = state["checked"], state["stamp"]
        # The ledger, not the number of polling clients, sets the cadence.
        ramp = self._automatic and now < state.get("ramp_until", 0.)
        fast = ramp and state["cap"] < 4 and now < state.get("contended_until", 0.)
        interval = _CONTENDED_INTERVAL if fast else _START_INTERVAL if ramp else self._interval
        if checked is not None and 0 <= now - checked < interval:
            return
        if sample is None:
            return
        if type(sample) is str or not 0 <= now - sample.timestamp <= self._age:
            state.pop("ramp_until", None)
            state.pop("contended_until", None)
            state.pop("acoustic", None)
            state.pop("guidance", None)
            state.get("sustained_model", {}).pop("live", None)
            state.update(cap=1, good=0, reason=sample if type(sample) is str else "stale",
                         load=None, checked=now, memory=None, thermal=None, low_power=None, available=None,
                         headroom=None)
            _observe(state, self._recovery)
            return
        if stamp is not None and (sample.timestamp <= stamp or sample.timestamp - stamp < interval):
            return
        # A deferred probe may finish after a cold one-slot grant. It is
        # still the first observation, unlike recovery with a surviving job.
        first = self._automatic and checked is None and (not used.slots or state["reason"] == "startup")
        if first:
            state["ramp_until"] = now + _START_WINDOW
        ac = state["battery"] is True and sample.on_battery is False
        previous = _status(state)
        state.update(stamp=sample.timestamp, checked=now, load=sample.load,
                     available=sample.available_slots, memory=sample.memory_pressure,
                     thermal=sample.thermal_pressure, low_power=sample.low_power,
                     headroom=sample.available_memory_bytes, headroom_stamp=sample.timestamp)
        if sample.on_battery is not None:
            state["battery"] = sample.on_battery
        width = sample.available_slots or self.limits.slots
        ceiling = min(self.limits.slots, max(1, width - self._reserve))
        preference = _preference(state)
        acoustic = _step(preference, previous, sample, ceiling, used.slots, self._age, state["battery"])
        data = _advance(state.get("guidance"), sample, acoustic, self._age)
        state["guidance"] = data
        forecast = _forecast(data)
        acoustic = _anticipate(acoustic, forecast, used.slots, state["cap"])
        heat_cap, heat_reason = _heat_cap(forecast, used.slots, ceiling, acoustic.mode == "performance")
        state["acoustic"] = asdict(acoustic)
        sustained._observe_load(state, sample, acoustic, preference, used.slots, width, self._age)
        if state["battery"] or sample.low_power:
            ceiling = min(ceiling, max(1, self.limits.slots // 2))
        # Total utilization already includes our running jobs. Only spend
        # additional observed headroom, leaving room for the desktop.
        reason = "capacity"
        if sample.load is not None:
            spare = floor(width * (1 - sample.load) + 1e-9) - self._reserve
            target = max(1, used.slots + spare)
            if target < ceiling:
                ceiling, reason = target, "load"
        else:
            ceiling, reason = 1, "missing"
        if acoustic.slot_limit < ceiling:
            ceiling, reason = acoustic.slot_limit, acoustic.reason
        if heat_reason and heat_cap <= ceiling:
            ceiling, reason = heat_cap, heat_reason
        for name, value in (("memory", sample.memory_pressure), ("thermal", sample.thermal_pressure),
                            ("io", sample.io_pressure), ("throttled", sample.throttled)):
            if (value or 0) >= .85:
                ceiling, reason = 1, name
                break
        previous_cap, previous_reason = state["cap"], state["reason"]
        if ceiling <= state["cap"]:
            state.update(cap=ceiling, good=0, reason=reason)
        elif ac:
            state.update(good=0, reason="ac_settling")
        else:
            state["good"] += 1
            if state["good"] >= self._recovery:
                state.update(cap=state["cap"] + 1, good=0, reason="recovery")
            else:
                state["reason"] = "settling"
        # A waiting queue needs two distinct observations at the same
        # plateau. A single tiny first counter delta is not a plateau.
        settled = (state["reason"] == previous_reason == reason and ceiling == previous_cap)
        pressure = any((value or 0) >= .5 for value in (
            sample.thermal_pressure, sample.memory_pressure, sample.io_pressure, sample.throttled))
        if (state["cap"] == self.limits.slots or settled
                or (not first and (sample.load is None or sample.load >= .85))
                or pressure or ac or heat_reason
                or acoustic.reduced_to is not None or now >= state.get("ramp_until", 0.)):
            state.pop("ramp_until", None)
        if "ramp_until" not in state or state["cap"] >= 4:
            state.pop("contended_until", None)
        _observe(state, self._recovery)

    def _attach_queue(self, scope):
        # Windows denies delete sharing on these opens. A POSIX path could
        # instead refer to another inode on the next transaction.
        if os.name == "nt":
            key = id(scope)
            with self._transactions:
                self._queue_owners.add(key)
            try:
                scope.defer(lambda: self._detach_queue(key))
            except BaseException:
                self._detach_queue(key)
                raise

    def _detach_queue(self, key):
        if os.name != "nt":
            return
        with self._transactions:
            if key not in self._queue_owners:
                return
            self._queue_owners.remove(key)
            if not self._queue_owners:
                with ExitStack() as stack:
                    while self._lock_files:
                        stack.callback(self._lock_files.popitem()[1].close)

    @contextmanager
    def _probe_lock(self, path, *, existing=False):
        # Called only under _transactions. Reuse the open file, never the
        # lock or an earlier liveness decision. One gate and up to 8 probes.
        files = self._lock_files
        if not self._queue_owners or (path not in files and len(files) >= 9):
            with file_lock(path, _existing=existing):
                yield
            return
        from ..platform_storage._windows import lock
        with _phase("machine_lock_reuse" if path in files else "machine_lock_open"):
            stream = files.get(path)
            if stream is None:
                stream = files[path] = path.open("r+b" if existing else "a+b", buffering=0)
        try:
            with lock(stream, False, False):
                yield
        except BlockingIOError:
            raise
        except BaseException:
            files.pop(path).close()
            raise

    def _lease_live(self, index):
        path = self._directory / f"lease-{index}.lock"
        if os.name == "posix":
            # Keep the gate short. Use a fresh descriptor and the same flock
            # as file_lock, without allocating a buffered file for each probe.
            import fcntl
            fd = os.open(path, os.O_RDWR)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                return False
            finally:
                os.close(fd)
        try:
            with self._probe_lock(path, existing=True):
                return False
        except BlockingIOError:
            return True

    def _lease(self, index):
        path = self._directory / f"lease-{index}.lock"
        # The admission owns its OS lease until release or process death.
        return file_lock(path, _pass_fd=True)

    def _subscribe(self, admission):
        # A group owns the mapping. The machine cache cannot extend its life.
        calls = admission.group._calls
        if calls.page is None:
            page = self._page_ref() if self._page_ref is not None else None
            if page is None:
                page = _signals.open_page(self._directory)
                if page is not None:
                    self._page_ref = ref(page)
            if page is not None and os.name == "nt":
                # One subscription per group, shared across its admissions.
                # Tracebacks and diagnostic hooks may outlive every group.
                calls.release_page = self._release_page
                self._page_users += 1
            # A failed optional mapping should not cause I/O on every poll.
            calls.page = page if page is not None else False
        return calls.page or None

    def _release_page(self, page):
        # Serialize with subscription and snapshots. The last Windows owner
        # must release the file even when an exception still references page.
        with self._transactions:
            self._page_users -= 1
            if not self._page_users:
                self._page_ref = None
                page.close()

    @contextmanager
    def _ledger(self, claim=None, *, reset_model=False, subscriber=None):
        if os.getpid() != self._pid:
            raise RuntimeError("Create the machine budget inside each independent process.")
        # Threads of one host serialize only the local accounting transaction.
        # A different process holding the directory gate still causes an immediate retry.
        with self._transactions:
            entry = None
            with self._transaction(reset_model=reset_model, subscriber=subscriber) as current:
                state, used, now = current
                before = state["checked"], state["cap"], state["reason"], state.get("acoustic_budget")
                yield current
                after = state["checked"], state["cap"], state["reason"], state.get("acoustic_budget")
                if claim or before != after or (state["reason"] == "stale" and self._history
                                                and self._history[-1].usage.reason != "stale"):
                    entry = MachineDecision(now, self._usage(state, used, now), **(claim or {}))
            # The transaction may have failed at replace. Publish only after commit.
            if entry is not None:
                if (entry.blocked_by and self._history
                        and replace(entry, timestamp=self._history[-1].timestamp) == self._history[-1]):
                    return
                self._history.append(entry)

    @contextmanager
    def _transaction(self, *, reset_model=False, subscriber=None):
        self._ensure_directory()
        gate = self._probe_lock(self._directory / "admission.lock")
        try:
            with _phase("machine_gate"):
                gate.__enter__()
        except BlockingIOError as exc:
            raise ResourceBusy("machine_busy") from exc
        page = None
        try:
            if subscriber is not None:
                page = subscriber.machine_page = self._subscribe(subscriber)
            elif self._page_ref is not None:
                page = self._page_ref()
            _signals.mark(page, True)
            path = self._directory / "machine-v1.json"
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                raw = None
            if raw is None:
                # Never turn a lost ledger into a second budget. Only the
                # recovery path scans sidecars, under the same admission gate.
                for sidecar in self._directory.iterdir():
                    if not sidecar.match("lease-*.lock"):
                        continue
                    try:
                        with file_lock(sidecar, _existing=True):
                            pass
                    except BlockingIOError as error:
                        raise MachineError("Live machine lease without a ledger.") from error
                state = self._initial()
            else:
                digest, sep, body = raw.partition(b"\n")
                if not sep or sha256(body).hexdigest().encode() != digest:
                    raise ValueError("Invalid machine ledger checksum.")
                state = json.loads(body)
            if subscriber is not None and page is not None:
                # Sample BEFORE checking the OS locks. A release racing the
                # check must either free capacity or change a watched byte.
                if state["records"] and subscriber.plan is None:
                    subscriber.machine_before = page[:]
            live = []
            used = Resources()
            # A paused owner keeps its lock indefinitely. Only an unlocked
            # record can be reclaimed, including after an unclean exit.
            with _phase("machine_leases"):
                seen = set()
                for record in state["records"]:
                    index, grant, _, minimum = record
                    if type(index) is not int or index < 0 or index in seen:
                        raise ValueError("Invalid machine lease.")
                    seen.add(index)
                    try:
                        held = self._lease_live(index)
                    except FileNotFoundError as error:
                        raise MachineError("Missing machine lease file.") from error
                    if held:
                        live.append(record)
                        if grant is not None:
                            used = used._change(_unpack(grant), 1)
            if state["profile"] != self._profile:
                if live:
                    raise MachineProfileConflict("Conflicting machine budgets in one directory.")
                state = self._initial()
            state["records"] = live
            self._validate_turns(state, live)
            if "learning" in state:
                from .learning import _restore
                _restore(state, self.limits.slots)
            if not 1 <= state["cap"] <= self.limits.slots or used.exceeds(self.limits):
                raise ValueError("Invalid machine accounting.")
            now = monotonic()
            # Optional short-lived return tickets in the existing journal. A
            # crashed or old client cannot leave CPU permanently fenced off.
            if "returns" in state:
                parked = {str(i) for i, grant, _, _ in live if grant is not None and not grant[0]}
                tickets = state["returns"]
                if type(tickets) is not dict:
                    raise ValueError("Invalid continuation tickets.")
                for key, ticket in tuple(tickets.items()):
                    if (type(ticket) is not list or len(ticket) != 2 or type(ticket[0]) is not int
                            or not 1 <= ticket[0] <= self.limits.slots or type(ticket[1]) not in (int, float)):
                        raise ValueError("Invalid continuation ticket.")
                    if key not in parked or not 0 <= now - ticket[1] <= 1.:
                        del tickets[key]
                if not tickets:
                    del state["returns"]
            stamp = state["stamp"]
            guidance = state.get("guidance")
            if guidance is not None and (not isinstance(guidance, dict) or guidance.get("version") != 1
                                         or guidance.get("stamp") != stamp or _status(state) is None):
                state.pop("guidance", None)
            if state.get("headroom_stamp") != stamp:
                # An older peer can advance the shared sample without probing RAM.
                state["headroom"] = None
                for row in state.get("learning", {}).values():
                    row.update(stable=0, wins=0)
            if stamp is not None and not 0 <= now - stamp <= self._age:
                state.pop("ramp_until", None)
                state.pop("contended_until", None)
                state.pop("acoustic", None)
                state.pop("guidance", None)
                state.update(cap=1, good=0, reason="stale", stamp=None, load=None, checked=None,
                             memory=None, thermal=None, low_power=None, available=None, headroom=None)
                for row in state.get("learning", {}).values():
                    row.update(stable=0, wins=0, last=None)
            try:
                if not reset_model:
                    sustained._restore_model(state, now)
            except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
                raise MachineError("Invalid sustained-load model.") from error
            yield state, used, now
            body = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
            data = sha256(body).hexdigest().encode() + b"\n" + body
            if raw != data:
                with _phase("machine_publish"):
                    started = perf_counter()
                    pending = path.with_suffix(".tmp")
                    if pending.write_bytes(data) != len(data):
                        raise OSError("Incomplete machine ledger.")
                    os.replace(pending, path)
                    self._publish_seconds = .75 * self._publish_seconds + .25 * (perf_counter() - started)
            # A modest background load can reduce headroom without constituting
            # a pressure alert. Do not pause compression or prefetch in that case.
            self._ramp_until = state.get("ramp_until", 0.) if self._automatic else 0.
            self._contended_until = (min(self._ramp_until, state.get("contended_until", 0.))
                                     if state["cap"] < 4 else 0.)
            signal = state["reason"]
            if signal == "load" and (state["load"] or 0.) < .85:
                signal = None
            self._signal = ((state["stamp"], signal) if state["stamp"] is not None and
                            signal in ("load", "thermal", "io", "memory", "throttled") else None)
            total = sum(grant[0] for _, grant, _, _ in state["records"] if grant)
            self._width_hint = ((state["stamp"], total, state["cap"], sustained._limit(state, 1))
                                if state["stamp"] is not None else None)
            turns = state.get("turns", {})
            waiting = self._waiting(state, now) if turns else ()
            due = None
            recording = protected = disk = False
            for record in waiting:
                hint = turns.get(str(record[0]))
                if hint is None:
                    continue
                recording |= hint[1] == _LANES["acquisition"]
                protected |= _protected(hint, now)
                if hint[3]:
                    disk |= bool(hint[3][2])
                    # Include CPU/RAM-only budgets. A computation can issue
                    # journal writes without reserving temporary disk space.
                    if hint[1] == _ORDINARY:
                        deadline = now if hint[2] >= _MAX_PASSES else hint[0] + _SERVICE_WINDOW
                        if due is None or deadline < due:
                            due = deadline
            self._queue_hint = (now, recording, bool(waiting), protected)
            self._compute_hint = (now, due) if due is not None else None
            # Use only already validated lease records. Automatic CPU/RAM
            # profiles omit disk bytes and can still react to measured writes.
            if disk or any(r[1] and r[1][2] for r in state["records"]):
                self._disk_hint = now
        finally:
            try:
                _signals.mark(page, False)
            finally:
                gate.__exit__(None, None, None)

    @staticmethod
    def _validate_turns(state, live):
        if "contended_until" in state:
            end = state["contended_until"]
            if type(end) not in (int, float) or not isfinite(end):
                raise ValueError("Invalid startup observation window.")
            if "ramp_until" not in state:
                state.pop("contended_until")
        if "turns" in state:
            # Match both the OS lease and the timestamp. A v1 peer may
            # reuse an index without knowing about the optional hints.
            turns = state["turns"]
            if type(turns) is not dict:
                raise ValueError("Invalid machine turns.")
            active = {str(r[0]): r[2] for r in live if r[1] is None}
            for key, hint in tuple(turns.items()):
                if (type(hint) is not list or len(hint) != 4 or type(hint[0]) not in (int, float)
                        or not isfinite(hint[0]) or type(hint[1]) is not int or not 0 <= hint[1] <= _ORDINARY
                        or type(hint[2]) is not int or not 0 <= hint[2] <= _MAX_PASSES):
                    raise ValueError("Invalid machine turn.")
                if active.get(key) != hint[0]:
                    del turns[key]
                elif hint[3] is not None:
                    if type(hint[3]) is not list or len(hint[3]) != 7:
                        raise ValueError("Invalid pending resources.")
                    try:
                        _unpack(hint[3])
                    except (TypeError, ValueError, IndexError) as error:
                        raise ValueError("Invalid pending resources.") from error
            if not turns:
                del state["turns"]

    def _waiting(self, state, now):
        # A dormant queue can lose its turn, never an active grant.
        return [r for r in state["records"] if r[1] is None and 0 <= now-r[2] <= _TURN_LIFETIME
                and r[3] <= state["cap"]]

    def _competes(self, minimum, hint, remaining, total, request):
        # A shortage that existed *before* this grant matters only if the
        # newcomer needs some of that same resource. Keep legacy turns exclusive.
        if minimum > remaining or not hint or hint[3] is None:
            return True
        wanted = hint[3]
        for needed, taken, after, cap in zip(wanted[1:6], request._values()[1:],
                                             total._values()[1:], self.limits._values()[1:]):
            if taken and after + needed > cap:
                return True
        if request.units and wanted[6]:
            adding, allocated, ceilings = dict(request.units), dict(total.units), dict(self.limits.units)
            for name, count in wanted[6]:
                if name in adding and allocated[name] + count > ceilings[name]:
                    return True
        return False

    def _turn(self, state, waiting, index, lane, remaining, total, request, now):
        """Return a blocker or the competing tickets to age after local admission."""
        if not waiting:
            return None, ()
        turns = state.get("turns", {})
        own = turns.get(str(index))
        priority = -1 if own and _protected(own, now) and any(r[0] == index for r in waiting) else lane
        older = True
        passed = []
        for record in waiting:
            if record[0] == index:
                older = False
                continue
            hint = turns.get(str(record[0]))
            rank = (-1 if _protected(hint, now) else hint[1]) if hint else _ORDINARY
            if not older and rank >= priority:
                continue
            if not self._competes(record[3], hint, remaining, total, request):
                continue
            if rank <= priority:
                return record[0], ()
            passed.append(record)
        return None, passed

    def queue_usage(self):
        """Inspect shared queue pressure without sampling hardware or requesting a turn."""
        with self._ledger() as (state, used, now):
            waiting = self._waiting(state, now)
            turns = state.get("turns", {})
            active = parked = dormant = limited = 0
            for _, grant, stamp, minimum in state["records"]:
                if grant is not None:
                    if grant[0]:
                        active += 1
                    else:
                        parked += 1
                elif not 0 <= now - stamp <= _TURN_LIFETIME:
                    dormant += 1
                elif minimum > state["cap"]:
                    limited += 1
            protected = acquisition = slots = memory = disk = transfer = units = unknown = 0
            compute = guarded = 0
            free_slots = state["cap"] - used.slots
            ceilings = dict(self.limits.units)
            held = dict(used.units)
            for index, _, _, minimum in waiting:
                hint = turns.get(str(index))
                if hint:
                    protected += _protected(hint, now)
                    if hint[1] == _ORDINARY and hint[3] is not None:
                        compute += 1
                        guarded += _protected(hint, now)
                    acquisition += hint[1] == _LANES["acquisition"]
                slots += minimum > free_slots
                if not hint or hint[3] is None:
                    unknown += 1
                    continue
                need = _unpack(hint[3])
                memory += used.memory_bytes + need.memory_bytes > self.limits.memory_bytes
                disk += (used.disk_bytes + need.disk_bytes > self.limits.disk_bytes or
                         used.files + need.files > self.limits.files)
                transfer += (used.transfers + need.transfers > self.limits.transfers or
                             used.transfer_bytes + need.transfer_bytes > self.limits.transfer_bytes)
                units += any(held.get(k, 0) + v > ceilings.get(k, 0) for k, v in need.units)
            return MachineQueueUsage(self._automatic, self.limits, used, state["cap"], active, parked,
                                     len(state.get("returns", {})), len(waiting), dormant, limited,
                                     protected, acquisition, slots, memory, disk, transfer, units, unknown,
                                     compute, guarded)

    def _usage(self, state, used, now):
        data = state.get("guidance")
        waiting = self._waiting(state, now)
        turns = state.get("turns", {})
        ingress = sum(1 for r in waiting if str(r[0]) in turns and turns[str(r[0])][1] == 0)
        phase = ("cold" if state["stamp"] is None else
                 "adaptive" if now < state.get("ramp_until", 0.) else "steady")
        return MachineUsage(used, state["cap"], state["reason"], len(waiting),
                            state["load"], state["battery"], state["stamp"], state["available"],
                            state["memory"], state["thermal"], state["low_power"], state.get("headroom"),
                            _status(state), SensorStatus(**data["sensors"]) if data else None,
                            _forecast(data) if data else None, sustained._status(state),
                            sum(grant is not None and not grant[0] for _, grant, _, _ in state["records"]),
                            len(state.get("returns", {})), ingress, phase)

    def _snapshot(self, sample):
        with self._ledger() as (state, used, now):
            self._adjust(state, sample, used, now)
            return self._usage(state, used, now)

    def usage(self):
        """Inspect the last shared decision and currently held job resources."""
        return self._snapshot(None)

    def refresh(self):
        """Refresh on demand. Starts and retries also drive this automatically."""
        return self._snapshot(self._sample())

    def refresh_hint(self):
        """Optional sizing snapshot for admitted work. None grants no extra resources."""
        try:
            return self.refresh()
        except ResourceBusy as exc:
            if exc.resource != "machine_busy":
                raise
            return None

    def _poll_active(self, *, deferred=False):
        # A long job may occupy the entire local queue, with no admissions
        # to drive sampling. Only a new observation needs a ledger transaction.
        sample = self._sample(fresh_only=True, deferred=deferred)
        if sample is None:
            return
        try:
            self._snapshot(sample)
        except (ResourceBusy, OSError, ValueError, RuntimeError):
            # Observation cannot revoke a running grant or strand its result.
            # The next admission must still validate the ledger under the gate.
            return

    @staticmethod
    def _return_reserve(state, owner=None):
        for key, (width, _) in state.get("returns", {}).items():
            if key == owner:
                break
            if width <= state["cap"]:
                return width
        return 0

    def _change_slots(self, admission, width, minimum):
        """Adjust only CPU on an existing live lease. Zero is parked, not an unowned ticket."""
        sample = self._sample(deferred=admission.defer_probe) if width else None
        claim = dict(requested_slots=width)
        with self._ledger(claim) as (state, used, now):
            record = next((r for r in state["records"] if r[0] == admission.machine_index), None)
            if record is None or record[1] is None or admission.machine_lease is None:
                raise MachineError("The live CPU lease was lost.")
            if width:
                if record[1][0]:
                    raise MachineError("Expected a suspended CPU grant.")
                self._adjust(state, sample, used, now)
                cap = (state["cap"] if admission.workload == "interactive"
                       else sustained._limit(state, minimum))
                key = str(admission.machine_index)
                reserve = 0 if admission.workload == "interactive" else self._return_reserve(state, key)
                width = min(width, cap - used.slots - reserve)
                if width < minimum:
                    width = 0
                    claim["blocked_by"] = "machine_width" if minimum > cap else "machine_slots"
                    tickets = state.setdefault("returns", {})
                    if key not in tickets or now - tickets[key][1] >= .25:
                        tickets[key] = [minimum, now]
                else:
                    state.get("returns", {}).pop(key, None)
            elif record[1][0] != admission.held.slots:
                raise MachineError("Inconsistent CPU grant.")
            record[1][0] = width
            claim["granted_slots"] = width
        if not claim["requested_slots"]:
            _signals.notify(admission.machine_page, admission.machine_index, parked=True)
        return width

    def _claim(self, admission, request, queued, local_room, queue):
        if (queued and admission.plan is None and admission.workload not in _LANES
                and admission.reason != "machine_busy" and os.getpid() == self._pid
                and self._page_ref is not None and _signals.busy(self._page_ref())):
            with _phase("machine_busy_skip"):
                raise ResourceBusy("machine_busy")
        sample = self._sample(deferred=admission.defer_probe)
        claim = dict(requested_slots=request.slots)
        with self._ledger(claim, subscriber=admission) as (state, used, now):
            before, admission.machine_before = admission.machine_before, None
            self._adjust(state, sample, used, now)
            minimum = admission.min_slots or request.slots
            if admission.plan:
                minimum = min(i.resources.slots for i in admission.plan.options)
            cap = state["cap"] if admission.workload == "interactive" else sustained._limit(state, minimum)
            reserve = 0 if admission.workload == "interactive" else self._return_reserve(state)
            room = cap - used.slots - reserve
            if admission.min_slots is not None and room >= admission.min_slots:
                request = replace(request, slots=min(request.slots, room))
            # Device names, volumes and transfer policies are application-local
            # unless the owners explicitly agreed on a multidimensional profile.
            shared = Resources(request.slots, request.memory_bytes) if self._automatic else request
            total = used._change(shared, 1)
            reason = total.exceeds(self.limits)
            if (admission.min_slots or request.slots) > cap:
                reason = "width"
            elif request.slots > room:
                reason = "slots" if state["cap"] == self.limits.slots else "load"
            learning = admission.learning
            pause = learning.check(state, admission, request) if learning else None
            window = admission.start_window
            if window is not None and not pause:
                target = min(admission.request.slots, self.limits.slots)
                probe = bool(admission.trial and admission.trial.probe)
                if window.waiting(state, now, min(room, local_room), target, self._recovery, probe):
                    pause = "startup"
            if admission.plan and admission.plan.automatic_width and not learning and not reason:
                from .learning import _headroom
                headroom = _headroom(state)
                if headroom is not None and request.memory_bytes > headroom:
                    pause = "headroom"
            if pause:
                # A deferred trial must not hold the next turn of an unrelated queue.
                reason = pause
                admission.release_machine()
            records = state["records"]
            waiting = self._waiting(state, now)
            index = admission.machine_index
            lane = _LANES.get(admission.workload, _ORDINARY)
            blocker, passed = None, ()
            if not reason:
                blocker, passed = self._turn(state, waiting, index, lane, room - request.slots, total, shared, now)
                if blocker is not None:
                    reason = "turn"
            if self._automatic and used.slots and reason in ("load", "slots", "turn") and state["cap"] < 4:
                # Only a real collision can accelerate the existing ramp.
                # All clients share the same deadline and observation count.
                end = state.get("ramp_until", 0.) - _START_WINDOW + _CONTENDED_WINDOW
                if now < end:
                    state["contended_until"] = end
            if index is None and not pause and (not reason or (queued and reason != "width")):
                taken = {r[0] for r in records}
                index = next(i for i in range(len(taken)+1) if i not in taken)
                lock = self._lease(index)
                admission.machine_fd = lock.__enter__()
                admission.machine_lease, admission.machine_index = lock, index
                records.append([index, None, now, admission.min_slots or request.slots])
            if index is not None:
                record = next(r for r in records if r[0] == index)
                if not reason:
                    state.get("turns", {}).pop(str(index), None)
                    if not state.get("turns"):
                        state.pop("turns", None)
                    record[1] = _pack(shared)
                    record[2] = now
                    if learning:
                        learning.granted(state, index, request)
                elif now - record[2] >= 1:
                    if record not in waiting:
                        records.remove(record)
                        records.append(record)
                    record[2] = now
                if reason:
                    turns = state.setdefault("turns", {})
                    hint = turns.get(str(index))
                    # Preserve time protection across the one-second lease
                    # refresh, without adding a field to the shared journal.
                    skipped = 0
                    if hint and record in waiting:
                        # Aging alone must not trigger another ledger write.
                        skipped = _MAX_PASSES if record[2] != hint[0] and _protected(hint, now) else hint[2]
                    record[3] = admission.min_slots or request.slots
                    needs = replace(shared, slots=record[3]) if admission.min_slots is not None else shared
                    turns[str(index)] = [record[2], lane, skipped, _pack(needs)]
            admission.machine_limit = cap
            admission.machine_reason = (sustained._status(state).reason if cap < state["cap"] else state["reason"])
            claim.update(granted_slots=0 if reason else request.slots,
                         blocked_by="machine_" + reason if reason else None)
            if passed:
                # Only a contested bypass needs both approvals before publication.
                # Do not publish a second ledger update or attempt to undo a pass
                # against a possibly reused ticket after dropping the gate.
                try:
                    admission._stage_bypass(queue, request)
                except ResourceBusy:
                    # The tentative grant is not visible to any peer. Drop
                    # its lease after releasing the host lock.
                    admission.release_machine()
                    raise
                for peer in passed:
                    state.setdefault("turns", {}).setdefault(
                        str(peer[0]), [peer[2], _ORDINARY, 0, None])[2] += 1
        if reason:
            if before and queued and index is not None and lane == _ORDINARY:
                guarded = skipped >= _MAX_PASSES or now >= record[2] + _SERVICE_WINDOW
                # A protected ticket can pass an older unprotected one. Never
                # put it to sleep behind a merely predicted turn conflict.
                watch = _signals.watch(before, records, reason, needs, self.limits, blocker,
                                       index=index, waiting=() if guarded else waiting, turns=turns)
                if watch:
                    admission.machine_watch = watch, perf_counter_ns()
                    # Preserve a short watchdog for crashes, old owners,
                    # counter wrap and policy changes without a release.
                    delay = .004 if guarded else min(.008, record[2] + _SERVICE_WINDOW - monotonic())
                    admission.machine_retry_at = perf_counter() + max(0., delay)
                    raise ResourceBusy("machine_" + reason)
            # Only a batch that already owns a live turn can defer polling.
            # A gate collision is not a new resource decision. Preserve the
            # retry streak through it. Protecting a ticket does not free
            # a resource still held by a running job.
            if (admission.workload == "batch" and admission.plan is None and queued
                    and index is not None and hint
                    and reason in ("memory_bytes", "disk_bytes", "files", "turn", "slots")
                    and admission.reason in ("machine_" + reason, "machine_busy")):
                recording, _, protected = self._contention()
                admission.machine_retries = min(4, admission.machine_retries + 1)
                base = min(.002, max(.00075, self._publish_seconds))
                guarded = skipped >= _MAX_PASSES or now >= record[2] + _SERVICE_WINDOW
                ceiling = .002 if protected else .008 if recording else .006
                if guarded:
                    # No more than 4 ms between scheduled probes of occupied
                    # resources. A pure priority conflict can clear immediately.
                    ceiling = 0. if reason == "turn" else .004
                multiplier = 2 ** (admission.machine_retries - 1)
                delay = min(ceiling, base * multiplier * (2 if recording else 1))
                if not guarded:
                    delay = min(delay, max(0., record[2] + _SERVICE_WINDOW - monotonic()))
                admission.machine_retry_at = perf_counter() + delay if delay else 0.
            else:
                admission.machine_retries = 0
            raise ResourceBusy("machine_" + reason)
        admission.machine_retries = 0
        return request
