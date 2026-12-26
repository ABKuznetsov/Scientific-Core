"""Demand-driven graphs of deterministic direct methods for a single trusted local host."""
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from hashlib import sha256
import json
from types import MappingProxyType
from uuid import uuid4

from ..contracts import ContractData
from ..identity import ContentFingerprint, ObjectId
from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..project import ProjectChange, ProjectConflict
from ..provenance import Binding, ExecutionDetails
from ..revisions import Snapshot
from ..runtime import ValidationPolicy
from ..runtime.context import ExecutionContext, _active
from ..runtime.diagnostics import _phase, _counters
from ..runtime.reuse import _check_outputs, _fingerprint, _finish_reusable, _has_output_proof, _input_layout
from .scientific import FromOutput, ScientificStep, _check_links, _resolve_inputs


@dataclass(frozen=True, slots=True)
class SelectedInput:
    role: str
    object_id: ObjectId

    def __post_init__(self):
        _check_identifier(self.role, "Input role")
        if type(self.object_id) is not ObjectId:
            raise TypeError("Expected an object ID.")


@dataclass(frozen=True, slots=True)
class Calculation:
    """One deterministic method. Its stable step ID is distinct from each physical run ID."""
    step_id: str
    selection: Selection
    inputs: tuple[Binding | SelectedInput | FromOutput, ...]
    parameters: Snapshot
    environment: ContentFingerprint
    select_outputs: bool = False

    def __post_init__(self):
        _check_identifier(self.step_id, "Step ID")
        if type(self.selection) is not Selection or type(self.parameters) is not Snapshot:
            raise TypeError("Expected a pinned selection and parameter snapshot.")
        if type(self.environment) is not ContentFingerprint or type(self.select_outputs) is not bool:
            raise TypeError("Expected an environment fingerprint and a boolean selection policy.")
        if type(self.inputs) is not tuple or any(type(i) not in (Binding, SelectedInput, FromOutput) for i in self.inputs):
            raise TypeError("Expected immutable workflow input bindings.")
        for item in self.inputs:
            if type(item) is FromOutput:
                _check_identifier(item.role, "Input role")
                _check_identifier(item.step, "Source step")
                _check_identifier(item.output, "Output role")


class DependencyGraph:
    """Static dependencies. Resolve the project's selected inputs once per run."""

    def __init__(self, steps):
        self._nodes = {}
        self._parents = {}
        self._children = {}
        self._readers = {}
        for step in steps:
            if type(step) is not Calculation:
                raise TypeError("Expected a Calculation.")
            name = step.step_id
            if name in self._nodes:
                raise ValueError(f"Duplicate step {name}.")
            self._nodes[name] = step
            parents = dict.fromkeys(i.step for i in step.inputs if type(i) is FromOutput)
            self._parents[name] = tuple(parents)
            for parent in parents:
                self._children.setdefault(parent, []).append(name)
            for item in step.inputs:
                if type(item) is SelectedInput:
                    self._readers.setdefault(item.object_id, []).append(name)
        missing = self._children.keys() - self._nodes.keys()
        if missing:
            raise ValueError(f"Missing dependency {min(missing)}.")
        self._order = tuple(TopologicalSorter(self._parents).static_order())

    @property
    def order(self):
        return self._order

    def _closure(self, seeds, edges):
        pending = list(seeds)
        seen = set()
        while pending:
            step = pending.pop()
            if step not in self._nodes:
                raise ValueError(f"Unknown step {step}.")
            if step not in seen:
                seen.add(step)
                pending.extend(edges.get(step, ()))
        return tuple(name for name in self.order if name in seen)

    def required(self, targets):
        """Return the target steps and all their prerequisites in execution order."""
        return self._closure(targets, self._parents)

    def affected(self, *, objects=(), steps=()):
        """Conservative downstream closure for selection changes or changed calculations."""
        seeds = list(steps)
        for obj in objects:
            if type(obj) is not ObjectId:
                raise TypeError("Expected an object ID.")
            seeds.extend(self._readers.get(obj, ()))
        return self._closure(seeds, self._children)

    def _resolve(self, app, state, targets):
        requested = self.order if targets is None else self.required(targets)
        project = state.revision.project_id
        ports = {}
        plan = []
        for name in requested:
            node = self._nodes[name]
            inputs = tuple(Binding(item.role, app.store.selected(project, item.object_id))
                           if type(item) is SelectedInput else item
                           for item in node.inputs)
            step = ScientificStep(name, node.selection, inputs, node.parameters, node.select_outputs)
            ref = step.selection.capability.contract
            contract = app.contracts.get(ref.operation_id, ref.version)
            if contract.parameters is not None and contract.parameters != step.parameters.schema:
                raise ValueError(f"Invalid parameters for {name}.")
            _check_links(app, step, contract, ports)
            app.plugins.bind(step.selection, tuple(item for item in inputs if type(item) is Binding))
            plan.append((step, node.environment))
        return plan


@dataclass(frozen=True, slots=True)
class IncrementalResult:
    outputs: MappingProxyType
    executed: tuple[str, ...]
    reused: tuple[str, ...]


def _key(graph_id, step_id, request, releases, environment, layout):
    digest = _fingerprint(request, releases, environment, layout)
    return sha256(json.dumps([1, graph_id, step_id, digest], separators=(",", ":")).encode()).hexdigest()


class IncrementalWorkflow:
    """A session-local index over accepted computations. Recovery requires explicit host trust."""

    def __init__(self, app, project_id, graph_id, *, trust_history=False):
        _check_identifier(project_id, "Project ID")
        _check_identifier(graph_id, "Graph ID")
        if type(trust_history) is not bool:
            raise TypeError("Expected an explicit history trust policy.")
        app.store.current(project_id)
        self._app = app
        self._project = project_id
        self._graph = graph_id
        self._index = {}
        if trust_history:
            for event in app.commands.events():
                if event.before.project_id != project_id or not event.command_id.startswith("inc."):
                    continue
                try:
                    change = app.commands.accepted_change(event.command_id)
                except ValueError:
                    continue
                run = change.run
                if run and run.run_id == event.command_id and run.details:
                    key = event.command_id.split(".")[1]
                    if "incremental-sha256:" + key in run.details.reasons and _has_output_proof(change):
                        self._index[key] = (change, None)

    def run(self, steps, *, targets=None, after_step=None, cancelled=None):
        """Evaluate the requested closure. Each executed step publishes one command."""
        with _phase("incremental"):
            graph = steps if type(steps) is DependencyGraph else DependencyGraph(steps)
            app = self._app
            context = ExecutionContext(cancelled=cancelled, parent=_active.get())
            context.checkpoint()
            state = app.store.current(self._project)
            plan = graph._resolve(app, state, targets)
            outputs, executed, reused = {}, [], []
            for step, environment in plan:
                context.checkpoint()
                if app.store.current(self._project).revision != state.revision:
                    raise ProjectConflict("Project changed during incremental execution.")
                bindings = _resolve_inputs(step, outputs)
                result, hit, state = self._evaluate(step, environment, bindings, context)
                outputs[step.run_id] = result
                (reused if hit else executed).append(step.run_id)
                metrics = _counters()
                if metrics is not None:
                    metrics.reused_steps += int(hit)
                    metrics.executed_steps += int(not hit)
                if after_step is not None:
                    after_step(step.run_id)
                if app.store.current(self._project).revision != state.revision:
                    raise ProjectConflict("Project changed between workflow steps.")
            return IncrementalResult(MappingProxyType(outputs), tuple(executed), tuple(reused))

    def _evaluate(self, step, environment, bindings, context):
        app = self._app

        def check():
            context.checkpoint()
            self._check_binding(request, releases)
            if _input_layout(app, bindings) != layout:
                raise ProjectConflict("Input layout changed during execution.")
            if hit:
                for binding in source.run.outputs:
                    app.permissions.require(source.run.release, "read", binding.ref)
                _check_outputs(app, source)

        def current():
            return app.permissions._publication(check)

        request = app.runtime.capture(self._project, step.run_id, step.selection, bindings, step.parameters,
                                      validation=ValidationPolicy.REQUIRED)
        releases = app.plugins._dependency_releases(step.selection)
        layout = _input_layout(app, bindings)
        key = _key(self._graph, step.run_id, request, releases, environment, layout)
        source, handler = self._index.get(key, (None, None))
        hit = source is not None and (handler is None or handler is request.handler)
        if hit:
            with _phase("reuse"):
                _check_source(app, request, source.run)
            with current():
                state = app.store.current(self._project)
                if state.revision != request.expected:
                    raise ProjectConflict("Project changed while validating a reused result.")
            refs = tuple(b.ref for b in source.run.outputs)
            if step.select_outputs and not set(refs).issubset(state.refs):
                state = app.commands._apply_checked(uuid4().hex, ProjectChange(request.expected, select=refs), current)
            self._index[key] = (source, request.handler)
            return source.run.outputs, True, state

        command = "inc." + key + "." + uuid4().hex
        request = replace(request, run_id=command)
        change = _finish_reusable(app, request._execute(ExecutionContext(parent=context)))
        details = change.run.details or ExecutionDetails()
        details = replace(details, reasons=(*details.reasons, "incremental-sha256:" + key))
        run = replace(change.run, details=details)
        refs = tuple(b.ref for b in run.outputs) if step.select_outputs else ()
        check()
        change = replace(change, run=run, select=refs)
        state = app.commands._apply_checked(command, change, current)
        self._index[key] = (app.commands.accepted_change(command), request.handler)
        return run.outputs, False, state

    def _check_binding(self, request, releases):
        app = self._app
        app.runtime._require_open()
        _, handler = app.plugins.bind(request.selection, request.data.inputs)
        if handler is not request.handler or releases != app.plugins._dependency_releases(request.selection):
            raise ValueError("Method binding changed during execution.")


def _check_source(app, request, run):
    capability = request.selection.capability
    if (run.release != request.selection.release or run.method != capability.method
            or run.contract != capability.contract or run.inputs != request.data.inputs
            or (run.prepared_parameters or run.parameters) != request.data.parameters
            or run.requested_parameters is not None or run.namespace != app.store.namespace):
        raise ValueError("Receipt does not match the requested calculation.")
    for binding in run.outputs:
        app.permissions.require(run.release, "read", binding.ref)
    revisions = [app.store.revisions.get(b.ref) for b in run.outputs]
    values = [(b.role, r.snapshot) for b, r in zip(run.outputs, revisions)]
    app.runtime._validate([("effective parameters", run.parameters), *values], request.validation,
                          revisions=revisions)
    data = ContractData(run.inputs, run.outputs, run.parameters)
    app.contracts._require_valid(run.contract, data, app.store.revisions,
                                 provenance=app.store.provenance, resolver=app.runtime.resolver)
