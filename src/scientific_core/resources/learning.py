"""Bounded feedback for equivalent CPU tasks in a managed queue."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from ..identity.keys import _check_identifier
from .budget import ResourceBusy
from .hardware import ExecutionPlan, discover
from .machine import MachineError
from .sustained import _limit


@dataclass(frozen=True, slots=True)
class Continuation:
    """Additional jobs at the selected per-job CPU and RAM cost, before actual admission."""
    workers: int
    implementation: str | None
    reason: str
    learned_workers: int
    worker_ceiling: int
    stable_samples: int
    successes: int
    interruptions: int
    slots_per_worker: int = 0
    memory_bytes_per_worker: int = 0


@dataclass(frozen=True, slots=True)
class _Trial:
    generation: int
    workers: int
    memory: int
    began: float
    representative: bool
    probe: bool


def _restore(state, limit):
    """Keep live lease membership only. A damaged profile must not become a fresh grant."""
    rows = state.get("learning", {})
    if type(rows) is not dict or len(rows) > 64:
        raise MachineError("Invalid local learning history.")
    if not rows:
        return
    running = {str(r[0]) for r in state["records"] if r[1] is not None}
    for row in rows.values():
        counts = ("width", "ceiling", "minimum", "bytes", "stable", "successes", "wins", "interruptions")
        if (type(row) is not dict or type(row.get("active")) is not dict or
                type(row.get("draining")) is not bool or type(row.get("probe", False)) is not bool or
                "last" not in row or
                any(type(row.get(k)) is not int or row[k] < 0 for k in counts) or
                not 1 <= row["width"] <= row["ceiling"] <= limit or not row["minimum"]):
            raise MachineError("Invalid local learning evidence.")
        row["active"] = {k: v for k, v in row["active"].items() if k in running}


def _interrupt(row, width, stamp, *, failed_bytes=None):
    # A sustained warning and late completions from its cohort are one incident.
    if failed_bytes is not None:
        row["bytes"] = min(row["bytes"], failed_bytes - 1)
    if not row["draining"]:
        row["interruptions"] += 1
        if failed_bytes is None and width > 1:
            row["ceiling"] = min(row["ceiling"], width - 1)
        row.update(width=1, wins=0, draining=True, probe=True)
    row.update(stable=0, last=stamp)


def _allowance(state):
    # Without a separate pressure reading leave more of the estimate to other work.
    available = state.get("headroom")
    if available is not None:
        return available // 2 if state["memory"] is None else available * 3 // 4


def _headroom(state):
    """Reserve desktop headroom. Debit only active grants made since the last sample."""
    budget = _allowance(state)
    if budget is None:
        return None
    return max(0, budget - sum(grant[1] for _, grant, start, _ in state["records"]
                               if grant is not None and start >= state["stamp"]))


def _signal(state):
    memory = state["memory"]
    if memory is not None and memory >= .85:
        return "memory"
    if state["load"] is None or (memory is None and state.get("headroom") is None):
        return "telemetry"
    if state["reason"] in ("thermal", "io", "throttled"):
        return state["reason"]
    if state["load"] >= .85:
        return "load"
    return None


def _observe(state, recovery):
    """Called exactly once per accepted machine observation, including from other hosts."""
    memory = state["memory"]
    allowance = _allowance(state)
    for row in state.get("learning", {}).values():
        active = row["active"]
        if memory is not None and memory >= .85 and active:
            _interrupt(row, len(active), state["stamp"])
        if (_signal(state) or row["draining"] and (active or (memory or 0) > .70)
                or allowance is not None and allowance < row["minimum"]):
            row.update(stable=0, wins=0)
        else:
            row["stable"] = min(recovery, row["stable"] + 1)
            if row["stable"] >= recovery:
                row["draining"] = False


class _Learning:
    def __init__(self, group, profile, plan):
        _check_identifier(profile, "Workload profile")
        if group.machine is None:
            raise ValueError("An adaptive queue requires a machine budget.")
        if (type(plan) is not ExecutionPlan or plan.input_reservation is not None or
                any(i.device != "cpu" or not i.resources.memory_bytes
                    for i in plan.options)):
            raise ValueError("Expected equivalent CPU options with explicit working bytes.")
        self.group = group
        self.machine = group.machine
        slots = min(group.limits.slots, group._host._width("batch"), self.machine.limits.slots)
        options = tuple(i for i in plan.options if not i.resources.exceeds(group.limits)
                        and i.resources.slots <= slots and self.machine._fits(i.resources))
        self.plan = replace(plan, options=options)
        self._max_workers = min(group.limits.slots, self.machine.limits.slots) // min(
            i.resources.slots for i in options)
        self._probing = False
        hardware = discover()
        cpu = hardware.devices[0]
        # Neither the workload label nor identifiers from client code enter the ledger.
        configuration = (hardware.system, cpu.architecture, cpu.logical_cores, cpu.usable_cores,
                         cpu.performance_levels, cpu.memory_bytes, self.machine._profile,
                         group.limits.slots, group.limits.memory_bytes)
        variants = [(i.name, i.contract, i.dtype, i.precision, i.resources.memory_bytes) for i in options]
        if any(i.resources.slots > 1 for i in options):
            # A change in the preferred width needs its own concurrency evidence.
            variants = [v + (i.resources.slots,) for v, i in zip(variants, options)]
        else:
            variants.sort()  # Preserve the original single-slot profile key.
        self.key = sha256(json.dumps([profile, configuration, variants]).encode()).hexdigest()
        self._feedback = None

    def _row(self, state):
        rows = state.setdefault("learning", {})
        if self.key not in rows:
            if len(rows) >= 64:
                idle = next((k for k, row in rows.items() if not row["active"]), None)
                if idle is None:
                    raise ResourceBusy("learning_capacity")
                del rows[idle]
            rows[self.key] = dict(width=1, ceiling=self._max_workers,
                                  minimum=min(i.resources.memory_bytes for i in self.plan.options),
                                  bytes=self.group.limits.memory_bytes, wins=0, successes=0,
                                  interruptions=0, stable=0, draining=False, last=None, active={})
        return rows[self.key]

    def ordered(self, options):
        """Prefer the narrowest feasible option for the first job after a warning."""
        if self._probing:
            return sorted(options, key=lambda i: i.resources.slots)
        return options

    def _pause(self, row, state):
        if signal := _signal(state):
            return signal
        if row["draining"] and row["active"]:
            return "draining"
        headroom = _headroom(state)
        if headroom is not None and headroom < row["minimum"]:
            return "headroom"
        if row["stable"] < self.machine._recovery:
            return "settling"
        if len(row["active"]) >= row["width"]:
            return "concurrency"
        return None

    def check(self, state, admission, request):
        """Recheck the profile inside the actual machine grant, not just at preview time."""
        row = self._row(state)
        reason = self._pause(row, state)
        if not reason and row.get("probe", False) != self._probing:
            return "settling"
        if not reason and request.memory_bytes > row["bytes"]:
            reason = "smaller_plan"
        if not reason and (available := _headroom(state)) is not None and request.memory_bytes > available:
            reason = "headroom"
        if not reason:
            # A narrower job cannot demonstrate that several wider jobs fit.
            # Compare the live grants from all hosts sharing this profile.
            preferred = next(i.resources for i in self.plan.options
                             if i.resources.memory_bytes <= row["bytes"])
            cost = [preferred.slots, preferred.memory_bytes]
            representative = (not state["reason"].startswith(("acoustic_", "thermal_forecast")) and
                              _limit(state, 1) == state["cap"] and
                              [request.slots, request.memory_bytes] == cost and
                              all(grant[:2] == cost for index, grant, _, _ in state["records"]
                                  if str(index) in row["active"]))
            admission.trial = _Trial(row["interruptions"], len(row["active"]) + 1,
                                     request.memory_bytes, state["stamp"], representative, self._probing)
        return reason

    def granted(self, state, index, request):
        self._row(state)["active"][str(index)] = request.memory_bytes

    def completed(self, admission, *, memory_error=False):
        # One observation per poll. A failed trial takes precedence over any success.
        if admission.yield_count and not memory_error:
            return
        trial = admission.trial
        if self._feedback is not None:
            previous, failed = self._feedback
            if failed and (not memory_error or previous.memory <= trial.memory):
                return
            if not memory_error and previous.workers >= trial.workers:
                return
        self._feedback = trial, memory_error

    def _apply(self, row, state):
        trial, failed = self._feedback
        if failed:
            _interrupt(row, trial.workers, state["stamp"], failed_bytes=trial.memory)
            return
        if trial.generation != row["interruptions"] or row["draining"]:
            return
        stamp = state["stamp"]
        if (state["memory"] or 0) >= .85:
            _interrupt(row, trial.workers, stamp)
        elif row["stable"] >= self.machine._recovery and stamp is not None and trial.workers == row["width"]:
            if stamp == trial.began:
                # Keep at most one observation for work shorter than a sampling interval.
                return self._feedback
            if stamp <= trial.began or stamp == row["last"]:
                return
            row["probe"] = False
            if (not trial.representative or state["reason"].startswith(("acoustic_", "thermal_forecast"))
                    or _limit(state, 1) < state["cap"]):
                return
            row["last"] = stamp
            row["successes"] += 1
            row["wins"] += 1
            # A system-wide warning may have been caused by unrelated work. Revisit
            # its ceiling only after a longer series at the reduced concurrency.
            if row["width"] == row["ceiling"] and row["wins"] >= 4 * self.machine._recovery:
                row["ceiling"] = min(row["ceiling"] + 1, self._max_workers)
                row.update(width=row["ceiling"], wins=0)
            elif row["width"] < row["ceiling"] and row["wins"] >= self.machine._recovery:
                row.update(width=min(row["width"] + 1, row["ceiling"]), wins=0)

    def update(self, *, previous_workers=None):
        machine = self.machine
        sample = machine._sample()
        try:
            with machine._ledger() as (state, used, now):
                row = self._row(state)
                machine._adjust(state, sample, used, now)
                if previous_workers is not None:
                    _interrupt(row, previous_workers, state["stamp"])
                pending = self._apply(row, state) if self._feedback else None
                pause = self._pause(row, state)
                free_jobs = row["width"] - len(row["active"])
                minimum = min(i.resources.slots for i in self.plan.options)
                free_slots = _limit(state, minimum) - used.slots
                available = machine.limits.memory_bytes - used.memory_bytes
                headroom = _headroom(state)
                if headroom is not None:
                    available = min(available, headroom)
            self._feedback = pending
            self._probing = row.get("probe", False)
        except (ResourceBusy, MachineError):
            raise
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            raise MachineError("Cannot update the local learning profile.") from error
        host = self.group._host
        if pause == "memory":
            host._trim_idle()
        with host._lock:
            available = min(available, host._capacity(self.group._path))
            free_slots = min(free_slots, host._slot_limit(host._controller.current(), "batch") - host._used.slots,
                             *(g.limits.slots - g._used.slots for g in self.group._path))
        options = [i for i in self.ordered(self.plan.options) if i.resources.memory_bytes <= row["bytes"]]
        fitting = [i for i in options if i.resources.slots <= free_slots]
        option = next((i for i in fitting if i.resources.memory_bytes <= available), None)
        reason = pause or self.group.pressure
        if not reason and option is None:
            if not options:
                reason = "smaller_plan"
            elif not fitting:
                reason = "slots"
            else:
                reason = "memory_bytes"
        slots = option.resources.slots if not reason else 0
        memory = option.resources.memory_bytes if not reason else 0
        workers = 0 if reason else min(free_jobs, free_slots // slots, available // memory)
        return Continuation(workers, option.name if workers else None,
                            reason or ("probe" if row["width"] == 1 else "learned"),
                            row["width"], row["ceiling"], row["stable"],
                            row["successes"], row["interruptions"], slots, memory)
