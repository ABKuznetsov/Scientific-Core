"""Immutable adaptive plans. Replay uses only typed data and accepted command receipts."""
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .quality import QualityReport

from ..identity import ContractRef, ProjectRevision, RevisionRef
from ..identity.keys import _check_identifier
from ..project import ProjectConflict
from ..provenance import Binding
from ..resources import Resources
from .incremental import Calculation, DependencyGraph
from .scientific import FromOutput, _resolve_inputs


class PlanLimitExceeded(ValueError):
    def __init__(self, dimension):
        self.dimension = dimension
        super().__init__(f"Adaptive plan exceeds {dimension}.")


def _number(value, minimum=1):
    if type(value) is not int or not minimum <= value < 2**63:
        raise ValueError("Invalid plan quantity.")


@dataclass(frozen=True, slots=True)
class PlanLimits:
    max_steps: int
    max_iterations: int
    max_time_ms: int
    max_memory_bytes: int

    def __post_init__(self):
        _number(self.max_steps)
        _number(self.max_iterations)
        _number(self.max_time_ms)
        _number(self.max_memory_bytes, 0)


@dataclass(frozen=True, slots=True)
class PlanStep:
    calculation: Calculation
    time_ms: int
    resources: Resources
    priority: int = 0

    def __post_init__(self):
        if type(self.calculation) is not Calculation or type(self.resources) is not Resources:
            raise TypeError("Expected a calculation and a resource request.")
        _number(self.resources.slots)
        _number(self.time_ms)
        _number(self.priority, 0)

    @property
    def name(self):
        return self.calculation.step_id


@dataclass(frozen=True, slots=True)
class PlanDecision:
    """One edit. Priorities are applied after replacements and additions."""
    choice: str
    add: tuple[PlanStep, ...] = ()
    replace: tuple[PlanStep, ...] = ()
    remove: tuple[str, ...] = ()
    priorities: tuple[tuple[str, int], ...] = ()
    complete: bool = False

    def __post_init__(self):
        _check_identifier(self.choice, "Choice")
        if type(self.complete) is not bool:
            raise TypeError("Expected an explicit completion flag.")
        for items in (self.add, self.replace, self.remove, self.priorities):
            if type(items) is not tuple:
                raise TypeError("Plan edits must be immutable.")
        if any(type(s) is not PlanStep for s in self.add + self.replace):
            raise TypeError("Expected PlanStep values.")
        for name in self.remove:
            _check_identifier(name, "Removed step")
        for item in self.priorities:
            if type(item) is not tuple or len(item) != 2:
                raise TypeError("Expected a priority pair.")
            _check_identifier(item[0], "Step")
            _number(item[1], 0)
        names = tuple(s.name for s in self.add + self.replace) + self.remove
        if len(set(names)) != len(names) or len(dict(self.priorities)) != len(self.priorities):
            raise ValueError("Ambiguous plan edit.")


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    token: str
    question: str
    rule: ContractRef
    revision: ProjectRevision
    inputs: tuple[RevisionRef, ...]


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    request: DecisionRequest | None
    revision: ProjectRevision
    decision: PlanDecision


@dataclass(frozen=True, slots=True)
class PlanState:
    workflow_id: str
    rule: ContractRef
    revision: ProjectRevision
    limits: PlanLimits
    pending: tuple[PlanStep, ...]
    outputs: MappingProxyType
    inputs: tuple[RevisionRef, ...] = ()
    decisions: tuple[DecisionRecord, ...] = ()
    request: DecisionRequest | None = None
    interrupted: str | None = None
    terminal: str | None = None
    attempts: int = 0
    charged_ms: int = 0
    charged_bytes: int = 0
    interrupted_steps: tuple[str, ...] = ()
    reused: tuple[tuple[str, str], ...] = ()
    seeded: tuple[tuple[str, str], ...] = ()
    checkpoints: tuple[tuple[str, str], ...] = ()
    quality: "QualityReport | None" = None

    @property
    def status(self):
        if self.terminal:
            return self.terminal
        if self.request:
            return "waiting"
        if self.interrupted:
            return "interrupted"
        return "ready" if self.pending else "idle"

    def next_step(self):
        return max(self._ready(), key=lambda s: s.priority, default=None)

    def _ready(self):
        started = set(self.interrupted_steps)
        return (s for s in self.pending if s.name not in started and all(
            i.step in self.outputs for i in s.calculation.inputs if type(i) is FromOutput))


def _work_key(step, outputs):
    """Only exactly equivalent, fully resolved requests may share a receipt."""
    calc = step.calculation
    return (calc.selection, _resolve_inputs(calc, outputs), calc.parameters, calc.environment,
            calc.select_outputs, step.time_ms, step.resources)


@dataclass(frozen=True, slots=True)
class _Plan:
    instance: str
    generation: int
    state: PlanState
    # Pins contain the SHA-256 of the operation descriptor and transitive releases.
    pins: dict
    retired: frozenset = frozenset()
    # A missing token marks a consumer detached from an already settled shared call.
    outstanding: tuple[tuple[str, str | None], ...] = ()
    cache_event: object | None = None

    @property
    def command(self):
        return f"sc.plan.{self.instance}.{self.generation}"

    def check_limits(self, limits, *, retry=None, addition=None):
        state = self.state
        started = set(state.interrupted_steps)
        pending = [s for s in state.pending if s.name == retry or s.name not in started]
        if addition is not None:
            pending.append(addition)
        costs = (("steps", state.attempts + len(state.reused) + len(pending), limits.max_steps),
                 ("iterations", len(state.decisions) + int(addition is not None), limits.max_iterations),
                 ("time_ms", state.charged_ms + sum(s.time_ms for s in pending), limits.max_time_ms),
                 ("memory_bytes", state.charged_bytes + sum(s.resources.memory_bytes for s in pending),
                  limits.max_memory_bytes))
        for name, value, limit in costs:
            if value > limit:
                raise PlanLimitExceeded(name)

    def _pending_graph(self):
        state = self.state
        nodes = {}
        for step in state.pending:
            if step.name in nodes or step.name in self.retired or step.name in state.outputs:
                raise ValueError("Duplicate or retired step ID.")
            # Accepted producers are roots with known concrete outputs.
            calc = step.calculation
            inputs = tuple(i for i in calc.inputs if type(i) is FromOutput and i.step not in state.outputs)
            nodes[step.name] = replace(calc, inputs=inputs)
        if self.pins.keys() != nodes.keys():
            raise ValueError("Mismatched plan pins.")
        return DependencyGraph(nodes.values())

    def validate(self):
        self.check_limits(self.state.limits)
        self._pending_graph()
        return self

    def transition(self, kind, payload, change=None):
        state = self.state
        if state.terminal:
            raise ValueError("Workflow already ended.")
        successor = replace(self, generation=self.generation + 1, cache_event=None)
        if kind == "cancel":
            if payload is not None:
                raise ValueError("Unexpected cancellation data.")
            return replace(successor, outstanding=(), state=replace(
                state, terminal="cancelled", request=None, interrupted=None, interrupted_steps=(), checkpoints=()))
        if kind == "discard":
            name, cascade = payload
            if type(cascade) is not bool or name not in state.interrupted_steps:
                raise ValueError("Expected an interrupted step and an explicit cascade flag.")
            removed = self._pending_graph().affected(steps=(name,))
            if len(removed) > 1 and not cascade:
                raise ValueError("Step still has dependents. Specify cascade=True to discard them.")
            tokens = dict(self.outstanding)
            del tokens[name]
            remaining = replace(state, interrupted=next(iter(tokens), None), interrupted_steps=tuple(tokens),
                                checkpoints=tuple(pair for pair in state.checkpoints if pair[0] in tokens))
            plan = replace(successor, state=remaining, outstanding=tuple(tokens.items()))
            return plan._edit(PlanDecision("discard", remove=removed), {})
        if kind == "ask" and state.status in ("idle", "ready"):
            question, token = payload
            _check_identifier(question, "Decision question")
            _check_identifier(token, "Request token")
            if len(state.decisions) >= state.limits.max_iterations:
                raise PlanLimitExceeded("iterations")
            refs = dict.fromkeys(state.inputs)
            refs.update(dict.fromkeys(b.ref for s in state.pending for b in s.calculation.inputs if type(b) is Binding))
            for results in state.outputs.values():
                refs.update(dict.fromkeys(b.ref for b in results))
            request = DecisionRequest(token, question, state.rule, state.revision, tuple(refs))
            return replace(successor, state=replace(state, request=request))
        if kind == "edit" and not state.interrupted:
            token, decision, pins = payload
            if token != (state.request.token if state.request else None):
                raise ProjectConflict("Decision does not match the outstanding request.")
            return successor._edit(decision, pins)
        if kind in ("begin", "retry", "fork"):
            if kind == "begin" and state.status == "ready":
                steps = (state.next_step(),)
                if steps[0].name != payload:
                    raise ValueError("Unexpected next step.")
            elif kind == "retry" and payload in state.interrupted_steps:
                steps = (next(s for s in state.pending if s.name == payload),)
            elif kind == "fork" and state.status in ("ready", "interrupted"):
                if type(payload) is not tuple or not payload or len(set(payload)) != len(payload):
                    raise ValueError("Invalid parallel attempt.")
                ready = {s.name: s for s in state._ready()}
                if any(name not in ready for name in payload):
                    raise ValueError("Step is blocked or already running.")
                steps = tuple(ready[name] for name in payload)
                first = steps[0]
                if any(self.pins[s.name] != self.pins[first.name] or
                       _work_key(s, state.outputs) != _work_key(first, state.outputs) for s in steps[1:]):
                    raise ValueError("Incompatible shared steps.")
            else:
                raise ValueError("Invalid attempt transition.")
            tokens = dict(self.outstanding)
            tokens.update((s.name, successor.command) for s in steps)
            started = replace(state, interrupted=next(iter(tokens)), interrupted_steps=tuple(tokens),
                              attempts=state.attempts + len(steps),
                              charged_ms=state.charged_ms + sum(s.time_ms for s in steps),
                              charged_bytes=state.charged_bytes + sum(s.resources.memory_bytes for s in steps))
            successor = replace(successor, state=started, outstanding=tuple(tokens.items()))
            successor.check_limits(state.limits)
            return successor
        if kind in ("accept", "accept_group") and state.interrupted:
            if kind == "accept":
                command = payload
                names = tuple(name for name, token in self.outstanding if token == command)
            else:
                command, names = payload
            tokens = dict(self.outstanding)
            if (type(command) is not str or type(names) is not tuple or not names
                    or len(set(names)) != len(names) or any(tokens.get(n) != command for n in names)
                    or change is None or change.expected != state.revision):
                raise ValueError("Missing or stale step receipt.")
            step = next(s for s in state.pending if s.name == names[0])
            calc = step.calculation
            run = change.run
            cap = calc.selection.capability
            if (run is None or run.run_id != command or run.contract != cap.contract
                    or run.release != calc.selection.release or run.method != cap.method
                    or run.inputs != _resolve_inputs(calc, state.outputs)
                    or (run.prepared_parameters or run.parameters) != calc.parameters
                    or run.requested_parameters is not None
                    or tuple(r.ref for r in change.revisions) != tuple(b.ref for b in run.outputs)
                    or change.select != (tuple(b.ref for b in run.outputs) if calc.select_outputs else ())
                    or change.remove):
                raise ValueError("Step receipt does not match the pinned plan.")
            accepted = dict.fromkeys(names, run.outputs)
            outputs = MappingProxyType({**state.outputs, **accepted})
            remaining = tuple(s for s in state.pending if s.name not in accepted)
            inputs = tuple(dict.fromkeys((*state.inputs, *(b.ref for b in run.inputs))))
            tokens = {n: (None if t == command else t) for n, t in self.outstanding if n not in accepted}
            completed = replace(state, pending=remaining, outputs=outputs, inputs=inputs,
                                interrupted=next(iter(tokens), None), interrupted_steps=tuple(tokens),
                                checkpoints=tuple(pair for pair in state.checkpoints if pair[0] in tokens),
                                revision=state.revision.next())
            return replace(successor, state=completed, outstanding=tuple(tokens.items()),
                           pins={k: v for k, v in self.pins.items() if k not in accepted})
        raise ValueError("Invalid adaptive workflow transition.")

    def _edit(self, decision, pins):
        state = self.state
        pending = {s.name: s for s in state.pending}
        versions = self.pins.copy()
        for name in decision.remove:
            if name not in pending:
                raise ValueError("Only pending steps can be removed.")
            del pending[name], versions[name]
        for step in decision.replace:
            if step.name not in pending:
                raise ValueError("Only pending steps can be replaced.")
            pending[step.name] = step
        for step in decision.add:
            if step.name in pending:
                raise ValueError("Step already exists.")
            pending[step.name] = step
        for name, priority in decision.priorities:
            if name not in pending:
                raise ValueError("Only pending steps can change priority.")
            pending[name] = replace(pending[name], priority=priority)
        if decision.complete and pending:
            raise ValueError("Resolve all pending steps before completion.")
        record = DecisionRecord(state.request, state.revision, decision)
        updated = replace(state, pending=tuple(pending.values()), request=None,
                          decisions=(*state.decisions, record), terminal="completed" if decision.complete else None)
        return replace(self, state=updated, pins={**versions, **pins},
                       retired=self.retired.union(decision.remove)).validate()
