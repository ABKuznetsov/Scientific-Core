"""Owner-driven, journaled plans for trusted direct calculations."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from uuid import uuid4

from ..commands.checkpoint import _canonical
from ..identity import ContractRef
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..persistence.journal import SessionJournal
from ..project import ProjectConflict
from ..provenance import Binding
from ..resources import ResourceGroup
from ..runtime import ValidationPolicy
from ..runtime.context import ExecutionContext, _active
from ..runtime.diagnostics import _phase, _counters
from .incremental import DependencyGraph, SelectedInput
from .plan import DecisionRecord, DecisionRequest, PlanDecision, PlanLimits, PlanLimitExceeded, PlanState, PlanStep
from .plan_log import Event
from .quality import QualityReport, check_outputs, refine
from .scientific import FromOutput, _resolve_inputs


def _pin(app, step):
    selection = step.calculation.selection
    ref = selection.capability.contract
    descriptor = app.contracts.get(ref.operation_id, ref.version)
    digest = sha256(_canonical(asdict(descriptor))).hexdigest()
    return digest, app.plugins._dependency_releases(selection)


def _concrete(calc, outputs):
    """Replace completed edges, leaving future links for incremental workflow validation."""
    inputs = []
    for item in calc.inputs:
        if type(item) is FromOutput and item.step in outputs:
            values = tuple(Binding(item.role, b.ref) for b in outputs[item.step] if b.role == item.output)
            if not values:
                raise ValueError("Missing selected output role.")
            inputs.extend(values)
        else:
            inputs.append(item)
    return replace(calc, inputs=tuple(inputs))


def _relations(app, calc):
    ref = calc.selection.capability.contract
    contract = app.contracts.get(ref.operation_id, ref.version)
    if not any(port.maximum != 0 for port in contract.outputs):
        raise ValueError("A calculation requires an output port.")
    bindings = tuple(i for i in calc.inputs if type(i) is Binding)
    if len(set(bindings)) != len(bindings):
        raise ValueError("Duplicate input binding.")
    links = tuple(i for i in calc.inputs if type(i) is FromOutput)
    deferred = {i.role for i in links}
    for relation in contract.relations:
        roles = {relation.left, relation.right}
        if relation.kind == "same_run" and roles & deferred:
            producers = {i.step for i in links if i.role in roles}
            if len(producers) > 1 or any(b.role in roles for b in bindings):
                raise ValueError("relation.different_runs: incompatible producer links")
    issues = [str(issue) for issue in app.relation_issues(ref, bindings)
              if not {issue.relation.left, issue.relation.right} & deferred]
    if issues:
        raise ValueError(tuple(issues))


class AdaptiveWorkflow:
    """A single host owns decisions. All transitions are durable before return."""

    def __init__(self, app, journal, project_id, workflow_id, *, rule, limits, resources, authorize, steps=None,
                 cache=None):
        _check_identifier(workflow_id, "Workflow ID")
        _check_identifier(project_id, "Project ID")
        if type(journal) is not SessionJournal or journal.app is not app:
            raise ValueError("Expected this session's journal.")
        if type(rule) is not ContractRef or type(limits) is not PlanLimits or not callable(authorize):
            raise TypeError("Expected a versioned rule, plan limits and host authorization.")
        if type(resources) is not ResourceGroup or resources._scope._owners is not app.lifecycle._owners:
            raise ValueError("Expected a resource group owned by this application.")
        self._app, self._journal, self._project = app, journal, project_id
        self._limits, self._resources, self._authorize = limits, resources, authorize
        if cache is not None:
            from .reuse import WorkflowCache
            if type(cache) is not WorkflowCache:
                raise TypeError("Expected a WorkflowCache.")
            cache._bind(app, project_id, resources, journal)
        self._cache = cache
        self._key = project_id, workflow_id
        self._busy = False
        if _active.get() is not None or app.commands._writing:
            raise RuntimeError("Nested workflow control is unavailable.")
        state = app.store.current(project_id)
        self._plan = app._plans.get(self._key)
        if steps is not None:
            if self._plan is not None:
                raise ProjectConflict("Workflow already exists. Omit steps to restore it.")
            pinned = tuple(self._freeze(s) for s in steps)
            pairs = tuple(_pin(app, s) for s in pinned)
            event = Event(workflow_id, uuid4().hex, 0, state.revision, "create", (rule, limits, pinned, pairs))
            self._plan = journal._plan_transition(event, None, self._preflight)
        else:
            if self._plan is None:
                raise KeyError(workflow_id)
            if self.state.rule != rule:
                raise ProjectConflict("Decision rule changed.")
            with self._owner(), app.commands._write_guard():
                if not self.state.terminal:
                    self._preflight(self._plan)

    @property
    def state(self) -> PlanState:
        """Immutable snapshot. Status interrupted also covers a started but unconfirmed attempt."""
        return self._plan.state

    @contextmanager
    def _owner(self):
        if self._busy or self._app.commands._writing or _active.get() is not None:
            raise RuntimeError("Nested workflow control is unavailable.")
        self._busy = True
        try:
            self._check()
            self._journal._require_current()
            with _phase("adaptive"):
                yield
        finally:
            self._busy = False

    def _check(self):
        self._app.commands._require_open()
        if self._resources._scope.closed:
            raise ScopeClosed("Workflow resource group closed.")
        if self._app._plans.get(self._key) is not self._plan:
            raise ProjectConflict("Stale workflow handle.")
        if self._app.store.current(self._project).revision != self.state.revision:
            raise ProjectConflict("Stale workflow inputs.")

    def _freeze(self, step):
        if type(step) is not PlanStep:
            raise TypeError("Expected a PlanStep.")
        calc = step.calculation
        inputs = tuple(Binding(i.role, self._app.store.selected(self._project, i.object_id))
                       if type(i) is SelectedInput else i for i in calc.inputs)
        return replace(step, calculation=replace(calc, inputs=inputs))

    def _allow(self, plan, step):
        if step.resources.exceeds(self._resources.limits):
            raise PlanLimitExceeded("resources")
        if step.resources.slots > self._resources._host._width("batch"):
            raise PlanLimitExceeded("slots")
        if self._authorize(step) is not True:
            raise PermissionError("Workflow step denied.")
        if _pin(self._app, step) != plan.pins[step.name]:
            raise ProjectConflict("Operation descriptor or provider dependencies changed.")

    def _preflight(self, plan, *, ctx=None):
        plan.check_limits(self._limits)
        state = plan.state
        if state.request and len(state.decisions) >= self._limits.max_iterations:
            raise PlanLimitExceeded("iterations")
        app = self._app
        if self._resources._scope.closed:
            raise ScopeClosed("Workflow resource group closed.")
        nodes = []
        for step in state.pending:
            self._allow(plan, step)
            nodes.append(_concrete(step.calculation, state.outputs))
        graph = DependencyGraph(nodes)
        try:
            graph._resolve(app, app.store.current(self._project), None)
        except KeyError as exc:
            raise ValueError("Unavailable workflow link or binding.") from exc
        for calc in nodes:
            _relations(app, calc)
        if ctx is not None:
            ctx.checkpoint()

    def _transition(self, kind, payload, check, change=None):
        plan = self._plan
        event = Event(self._key[1], plan.instance, plan.generation + 1, self.state.revision, kind, payload)
        self._plan = self._journal._plan_transition(event, plan, check, change=change)

    def request_decision(self, question):
        """Pause without holding a worker. Repeating the same outstanding question returns its token."""
        with self._owner():
            if self.state.request is not None:
                if self.state.request.question != question:
                    raise ProjectConflict("A different question is outstanding.")
                return self.state.request
            self._transition("ask", (question, uuid4().hex), self._preflight)
            return self.state.request

    def decide(self, decision, *, request=None) -> DecisionRecord:
        """Accept a host decision, or answer an exact saved question. Identical replies are idempotent."""
        with self._owner():
            return self._decide(decision, request)

    def _decide(self, decision, request, *, ctx=None):
        if type(decision) is not PlanDecision:
            raise TypeError("Expected a PlanDecision.")
        frozen = replace(decision, add=tuple(map(self._freeze, decision.add)),
                         replace=tuple(map(self._freeze, decision.replace)))
        if request is not None:
            if type(request) is not DecisionRequest:
                raise TypeError("Expected the saved decision request.")
            for record in self.state.decisions:
                if record.request == request:
                    if record.decision != frozen:
                        raise ProjectConflict("Conflicting reply to a recorded request.")
                    return record
        if request != self.state.request:
            raise ProjectConflict("Stale or missing decision request.")
        pairs = tuple(_pin(self._app, step) for step in frozen.add + frozen.replace)
        self._transition("edit", (request.token if request else None, frozen, pairs),
                         lambda plan: self._preflight(plan, ctx=ctx))
        return self.state.decisions[-1]

    def cancel(self):
        """Close the plan permanently, preserving accepted results."""
        with self._owner():
            if self.state.status != "cancelled":
                self._transition("cancel", None, lambda _: self._check())
            return self.state

    def discard(self, step_id, *, cascade=False):
        """Retire an interrupted branch without retrying it or refunding its costs."""
        with self._owner():
            self._transition("discard", (step_id, cascade), self._preflight)
            return self.state

    def refine(self, goals, strategies, *, control, prepared=None, cancelled=None) -> QualityReport:
        """Run direct alternatives under the plan limits and select independently verified outputs."""
        with self._owner():
            return refine(self, goals, strategies, control, prepared, cancelled)

    def run(self, *, planner=None, max_steps=None, cancelled=None, max_workers=1,
            cancel_step=None, share_scope=None):
        """Drain ready work. At each idle point a planner may return one edit or a question ID."""
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("Expected a positive step limit.")
        if planner is not None and not callable(planner):
            raise TypeError("Expected a planner.")
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("Expected a positive worker limit.")
        if any(f is not None and not callable(f) for f in (cancelled, cancel_step, share_scope)):
            raise TypeError("Expected callable workflow controls.")
        with self._owner():
            if self.state.quality and self.state.quality.pending:
                raise ValueError("Pending output checks require refine or explicit retry.")
            ctx = ExecutionContext(cancelled=cancelled)
            count = 0
            while self.state.status in ("ready", "idle"):
                ctx.checkpoint()
                self._check()
                if max_steps is not None and count >= max_steps:
                    break
                if self.state.pending:
                    if self._cache is None and max_workers == 1 and cancel_step is None and share_scope is None:
                        self._execute(self.state.next_step(), False, cancelled)
                        count += 1
                    else:
                        from .parallel import drain
                        limit = None if max_steps is None else max_steps - count
                        count += drain(self, max_workers, limit, cancelled, cancel_step, share_scope)
                elif planner is None:
                    break
                else:
                    if len(self.state.decisions) >= min(self._limits.max_iterations, self.state.limits.max_iterations):
                        raise PlanLimitExceeded("iterations")
                    with self._app.commands._write_guard():
                        answer = planner(self.state)
                        ctx.checkpoint()
                    if type(answer) is str:
                        self._transition("ask", (answer, uuid4().hex), lambda plan: self._preflight(plan, ctx=ctx))
                    else:
                        self._decide(answer, None, ctx=ctx)
            return self.state

    def retry(self, step_id=None, *, cancelled=None, control=None):
        """Explicitly repeat one interrupted, replay-safe step. A retry consumes another allowance."""
        with self._owner():
            if self.state.status != "interrupted":
                raise ValueError("No interrupted attempt.")
            if step_id is None:
                if len(self.state.interrupted_steps) != 1:
                    raise ValueError("Specify which interrupted step to retry.")
                step_id = self.state.interrupted
            if step_id not in self.state.interrupted_steps:
                raise ValueError("Step has no interrupted attempt.")
            step = next(s for s in self.state.pending if s.name == step_id)
            reviewing = self.state.quality is not None and self.state.quality.pending is not None
            if reviewing and not callable(control):
                raise TypeError("Retry requires the owner's output control.")
            if not reviewing and control is not None:
                raise ValueError("Only a refinement step accepts output control.")
            if self._cache is None or reviewing:
                self._execute(step, True, cancelled, control=control)
            else:
                from .parallel import drain
                self._plan.check_limits(self._limits, retry=step_id)
                self._plan.check_limits(self.state.limits, retry=step_id)
                drain(self, 1, 1, cancelled, None, None, retry=step)
            return self.state

    def _execute(self, step, retry, cancelled, *, control=None):
        app = self._app
        self._plan.check_limits(self._limits, retry=step.name if retry else None)
        self._plan.check_limits(self.state.limits, retry=step.name if retry else None)
        calc = step.calculation
        inputs = _resolve_inputs(calc, self.state.outputs)
        with app.commands._write_guard():
            self._allow(self._plan, step)
            app.plugins.bind(calc.selection, inputs)
            _relations(app, replace(calc, inputs=inputs))

        def work(ctx):
            with app.commands._write_guard():
                request = app.runtime.capture(self._project, step.name, calc.selection, inputs, calc.parameters,
                                              validation=ValidationPolicy.REQUIRED)
                ctx.checkpoint()

            def before_start(plan):
                ctx.checkpoint()
                self._allow(plan, step)
                _, handler = app.plugins.bind(calc.selection, inputs)
                if handler is not request.handler:
                    raise ProjectConflict("Handler changed before execution.")
                self._check()
                ctx.checkpoint()
            self._transition("retry" if retry else "begin", step.name, before_start)
            request = replace(request, run_id=self._plan.command)
            with app.commands._write_guard():
                result = request.execute()
                change = app.runtime.finish(result)
                evidence = None
                if control is not None:
                    self._allow(self._plan, step)
                    app.plugins.bind(calc.selection, inputs)
                    change, evidence = check_outputs(self.state.quality, change, control, ctx)
                elif calc.select_outputs:
                    change = replace(change, select=tuple(b.ref for b in change.run.outputs))
                return ctx, request.handler, change, evidence

        ctx, handler, change, evidence = self._resources.run(
            work, request=step.resources, workload="batch", timeout=step.time_ms / 1000, cancelled=cancelled)
        def validate(_):
            ctx.checkpoint()
            self._allow(self._plan, step)
            ctx.checkpoint()
            _, current = app.plugins.bind(calc.selection, inputs)
            if current is not handler:
                raise ProjectConflict("Handler changed during execution.")
            self._check()

        if evidence is None:
            self._transition("accept", self._plan.command, validate, change)
        else:
            self._transition("review", (self._plan.command, evidence), validate, change)
        if (metrics := _counters()) is not None:
            metrics.executed_steps += 1
