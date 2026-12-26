"""Independent, owner-checked output selection for a local adaptive plan."""
from dataclasses import dataclass, replace
from math import isfinite
from types import MappingProxyType

from ..identity import RevisionRef, SchemaRef
from ..identity.keys import _check_identifier
from ..project import ProjectConflict
from ..runtime.context import ExecutionContext
from .plan import PlanDecision, PlanLimitExceeded, PlanStep, _number


def _magnitude(value):
    if type(value) not in (int, float) or value < 0 or (type(value) is float and not isfinite(value)):
        raise ValueError("Expected a finite nonnegative magnitude.")


@dataclass(frozen=True, slots=True)
class OutputGoal:
    role: str
    schema: SchemaRef
    absolute: float | None = None
    relative: float | None = None

    def __post_init__(self):
        _check_identifier(self.role, "Output role")
        if type(self.schema) is not SchemaRef or (self.absolute is None and self.relative is None):
            raise ValueError("Expected an output schema and an explicit tolerance.")
        for value in (self.absolute, self.relative):
            if value is not None:
                _magnitude(value)


@dataclass(frozen=True, slots=True)
class Control:
    """The host compares one revision with an independent reference in compatible units."""
    error: float
    reference: float

    def __post_init__(self):
        _magnitude(self.error)
        _magnitude(self.reference)


@dataclass(frozen=True, slots=True, kw_only=True)
class Strategy:
    """One direct invocation. Costs describe its internal series, including owner checks."""
    step: PlanStep
    targets: tuple[str, ...]
    peak_bytes: int | None
    call_ms: int
    calls: int = 1
    prepare_ms: int = 0
    transfer_ms: int = 0

    def __post_init__(self):
        if type(self.step) is not PlanStep or self.step.calculation.select_outputs:
            raise ValueError("A strategy requires a step without automatic selection.")
        if type(self.targets) is not tuple or not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("Expected distinct output targets.")
        for role in self.targets:
            _check_identifier(role, "Target")
        if self.peak_bytes is not None:
            _number(self.peak_bytes, 0)
        _number(self.calls)
        _number(self.call_ms, 0)
        _number(self.prepare_ms, 0)
        _number(self.transfer_ms, 0)
        _number(self.cost_ms(), 0)

    def cost_ms(self, *, prepared=False):
        if type(prepared) is not bool:
            raise TypeError("Expected a preparation flag.")
        return (0 if prepared else self.prepare_ms) + self.calls * self.call_ms + self.transfer_ms


@dataclass(frozen=True, slots=True)
class OutputReview:
    role: str
    ref: RevisionRef
    status: str
    control: Control | None


@dataclass(frozen=True, slots=True)
class Trial:
    strategy: Strategy
    prepared: bool
    reviews: tuple[OutputReview, ...] = ()

    @property
    def estimated_ms(self):
        return self.strategy.cost_ms(prepared=self.prepared)


@dataclass(frozen=True, slots=True)
class QualityReport:
    goals: tuple[OutputGoal, ...]
    trials: tuple[Trial, ...] = ()
    pending: Trial | None = None
    stopped: tuple[tuple[str, str], ...] = ()

    @property
    def latest(self):
        return MappingProxyType({r.role: r for trial in self.trials for r in trial.reviews})

    @property
    def confirmed(self):
        return MappingProxyType({key: r.ref for key, r in self.latest.items() if r.status == "confirmed"})

    @property
    def stops(self):
        return MappingProxyType(dict(self.stopped))


def _report(state, goals):
    if (type(goals) is not tuple or not goals or any(type(g) is not OutputGoal for g in goals)
            or len({g.role for g in goals}) != len(goals)):
        raise ValueError("Expected distinct immutable output goals.")
    if state.quality is None:
        return QualityReport(goals)
    if state.quality.goals != goals:
        raise ProjectConflict("Output goals changed. Use a separate workflow.")
    return state.quality


def _status(goal, evidence):
    if evidence is None:
        return "control_missing"
    if type(evidence) is str and evidence == "incompatible":
        return "incompatible"
    if type(evidence) is not Control:
        raise TypeError("Expected Control, None or 'incompatible'.")
    if goal.absolute is not None and evidence.error <= goal.absolute:
        return "confirmed"
    if not evidence.reference and goal.absolute is None:
        return "absolute_required"
    if evidence.reference and goal.relative is not None:
        # Compare the exact ratios of the supplied numbers without overflow or underflow.
        a, b = evidence.error.as_integer_ratio()
        c, d = evidence.reference.as_integer_ratio()
        p, q = goal.relative.as_integer_ratio()
        if a * d * q <= b * c * p:
            return "confirmed"
    return "tolerance"


def _candidates(report, change):
    roles = set(report.pending.strategy.targets) - report.confirmed.keys()
    values = {}
    for binding, revision in zip(change.run.outputs, change.revisions, strict=True):
        if binding.role in roles:
            if binding.role in values or binding.ref != revision.ref:
                raise ValueError("Ambiguous output revision.")
            values[binding.role] = revision
    if values.keys() != roles:
        raise ValueError("Missing output revision.")
    for goal in report.goals:
        if goal.role in roles:
            revision = values[goal.role]
            if revision.snapshot.schema != goal.schema:
                raise ValueError("Unexpected output schema.")
            yield goal, revision


def _review(report, change, evidence):
    if type(evidence) is not tuple:
        raise TypeError("Expected immutable output controls.")
    reviews, selected = [], []
    objects = {ref.object_id for ref in report.confirmed.values()}
    for (goal, revision), value in zip(_candidates(report, change), evidence, strict=True):
        status = _status(goal, value)
        reviews.append(OutputReview(goal.role, revision.ref, status, value if type(value) is Control else None))
        if status == "confirmed":
            if revision.ref.object_id in objects:
                raise ValueError("A confirmed output would replace another goal.")
            objects.add(revision.ref.object_id)
            selected.append(revision.ref)
    trial = replace(report.pending, reviews=tuple(reviews))
    return replace(report, pending=None, trials=(*report.trials, trial)), tuple(selected)


def check_outputs(report, change, control, ctx):
    evidence = []
    for goal, revision in _candidates(report, change):
        ctx.checkpoint()
        value = control(report.pending.strategy.step, goal, revision)
        _status(goal, value)
        evidence.append(value)
    ctx.checkpoint()
    _, selected = _review(report, change, tuple(evidence))
    return replace(change, select=selected), tuple(evidence)


def _cost_issue(strategy, prepared):
    if strategy.peak_bytes is None:
        return "memory_unknown"
    if strategy.peak_bytes > strategy.step.resources.memory_bytes:
        return "memory_budget"
    if strategy.cost_ms(prepared=prepared) > strategy.step.time_ms:
        return "time_budget"
    return None


_STOPS = frozenset(("time_budget", "memory_budget", "memory_unknown", "resources", "steps", "iterations",
                    "no_strategy", "incompatible", "control_missing", "tolerance", "absolute_required"))


def prepare_quality(plan, event, change, pins=None):
    """Apply the same checks to live publication and replay, without invoking host logic."""
    state = plan.state
    if event.kind == "review":
        command, evidence = event.payload
        report = state.quality
        if report is None or report.pending is None or change is None:
            raise ValueError("Unexpected output review.")
        successor = plan.transition("accept", command, replace(change, select=()))
        report, selected = _review(report, change, evidence)
        if selected != change.select:
            raise ValueError("Project selection differs from the verified outputs.")
    else:
        if state.status != "idle" or change is not None:
            raise ValueError("An idle plan is required.")
        goals, *data = event.payload
        report = _report(state, goals)
        missing = {g.role for g in goals} - report.confirmed.keys()
        if event.kind == "choose":
            strategy, prepared, _ = data
            if (type(strategy) is not Strategy or type(prepared) is not bool
                    or not missing.intersection(strategy.targets)
                    or not set(strategy.targets).issubset(g.role for g in goals)
                    or _cost_issue(strategy, prepared)):
                raise ValueError("Invalid strategy for the pending goals.")
            edit = PlanDecision("refine", add=(strategy.step,))
            successor = plan.transition("edit", (None, edit, pins))
            report = replace(report, pending=Trial(strategy, prepared), stopped=())
        else:
            stopped, = data
            if (not missing or type(stopped) is not tuple or len(stopped) != len(missing)
                    or {role for role, _ in stopped} != missing or any(code not in _STOPS for _, code in stopped)):
                raise ValueError("Invalid output stop reasons.")
            report = replace(report, stopped=stopped)
            successor = replace(plan, generation=plan.generation + 1, cache_event=None)
    return replace(successor, state=replace(successor.state, quality=report))


def _blocked(flow, strategy):
    step = strategy.step
    try:
        for limit in (flow.state.limits, flow._limits):
            flow._plan.check_limits(limit, addition=step)
    except PlanLimitExceeded as exc:
        return {"time_ms": "time_budget", "memory_bytes": "memory_budget"}.get(exc.dimension, exc.dimension)
    group = flow._resources
    if step.resources.memory_bytes > group.limits.memory_bytes:
        return "memory_budget"
    if step.resources.exceeds(group.limits) or step.resources.slots > group._host._width("batch"):
        return "resources"
    return _cost_issue(strategy, True)


def _compatible(flow, strategy, goals):
    from .adaptive import _concrete, _relations
    from .incremental import DependencyGraph
    app = flow._app
    ref = strategy.step.calculation.selection.capability.contract
    try:
        contract = app.contracts.get(ref.operation_id, ref.version)
        ports = {p.role: p.schema for p in contract.outputs if p.minimum == p.maximum == 1}
        if any(ports.get(role) != goals[role].schema for role in strategy.targets):
            return False
        calc = _concrete(strategy.step.calculation, flow.state.outputs)
        DependencyGraph((calc,))._resolve(app, app.store.current(flow._project), None)
        _relations(app, calc)
    except (KeyError, ValueError):
        return False
    return True


def _choose(flow, report, options, prepared, ctx):
    goals = {g.role: g for g in report.goals}
    confirmed, latest = report.confirmed, report.latest
    blocked, viable = {}, []
    for item, initial_issue in options:
        ctx.checkpoint()
        step = item.step
        targets = set(item.targets) - confirmed.keys()
        if not targets or step.name in flow.state.outputs or step.name in flow._plan.retired:
            continue
        reason = initial_issue or _blocked(flow, item)
        if not reason and not _compatible(flow, item, goals):
            reason = "incompatible"
        if not reason:
            warm = prepared(step) if prepared is not None and item.prepare_ms else False
            cost = item.cost_ms(prepared=warm)
            reason = _cost_issue(item, warm)
        if reason:
            for role in targets:
                blocked.setdefault(role, reason)
        else:
            viable.append((cost, item.peak_bytes, step.name, item, warm))
    ctx.checkpoint()
    if viable:
        return min(viable)[3:], ()
    stopped = tuple((role, blocked.get(role, latest[role].status if role in latest else "no_strategy"))
                    for role in goals if role not in confirmed)
    return None, stopped


def refine(flow, goals, strategies, control, prepared, cancelled):
    from .adaptive import _pin
    if not callable(control) or any(f is not None and not callable(f) for f in (prepared, cancelled)):
        raise TypeError("Expected owner callbacks.")
    report = _report(flow.state, goals)
    if flow.state.status != ("ready" if report.pending else "idle"):
        raise ValueError("Expected an idle plan or an unstarted refinement. Retry interrupted work explicitly.")
    if type(strategies) is not tuple or any(type(s) is not Strategy for s in strategies):
        raise TypeError("Expected a tuple of strategies.")
    roles = {g.role for g in goals}
    if (len({s.step.name for s in strategies}) != len(strategies)
            or any(not roles.issuperset(s.targets) for s in strategies)):
        raise ValueError("Ambiguous strategy names or unknown output targets.")
    ctx = ExecutionContext(cancelled=cancelled)

    def preflight(plan):
        flow._preflight(plan, ctx=ctx)

    # Pin all alternatives against the same selection, before the first project change.
    options = []
    for strategy in strategies:
        try:
            pinned = flow._freeze(strategy.step)
        except KeyError:
            options.append((strategy, "incompatible"))
        else:
            options.append((replace(strategy, step=pinned), None))
    while len(report.confirmed) < len(goals):
        flow._check()
        if report.pending is None:
            with flow._app.commands._write_guard():
                chosen, stopped = _choose(flow, report, options, prepared, ctx)
            if chosen is None:
                if stopped != report.stopped:
                    flow._transition("stop_refinement", (goals, stopped), preflight)
                return flow.state.quality
            strategy, warm = chosen
            payload = (goals, strategy, warm, _pin(flow._app, strategy.step))
            flow._transition("choose", payload, preflight)
        flow._execute(flow.state.pending[0], False, cancelled, control=control)
        report = flow.state.quality
    return report
