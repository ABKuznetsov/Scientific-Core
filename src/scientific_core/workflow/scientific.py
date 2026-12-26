"""Contract-checked links between local runtime calls, scheduled by Workflow."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass, replace

from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..provenance import Binding
from ..revisions import Snapshot
from ..runtime import ValidationPolicy
from ..tasks import Status
from . import Step, Workflow


@dataclass(frozen=True, slots=True)
class FromOutput:
    role: str
    step: str
    output: str


@dataclass(frozen=True, slots=True)
class ScientificStep:
    run_id: str
    selection: Selection
    inputs: tuple[Binding | FromOutput, ...]
    parameters: Snapshot
    select_outputs: bool = False
    timeout: float | None = None
    adapter: object = None

    def __post_init__(self):
        _check_identifier(self.run_id, "Run ID")
        if type(self.selection) is not Selection or type(self.parameters) is not Snapshot:
            raise TypeError("Expected a pinned selection and parameter snapshot.")
        if type(self.inputs) is not tuple or any(type(i) not in (Binding, FromOutput) for i in self.inputs):
            raise TypeError("Expected immutable workflow input bindings.")


def _resolve_inputs(step, previous):
    bindings = []
    for item in step.inputs:
        if isinstance(item, Binding):
            bindings.append(item)
        else:
            bindings.extend(Binding(item.role, b.ref) for b in previous[item.step] if b.role == item.output)
    return tuple(bindings)


def _check_links(app, step, contract, outputs):
    inputs = {p.role: p for p in contract.inputs}
    dependencies = []
    bounds = {p.role: [0, 0] for p in contract.inputs}
    for item in step.inputs:
        port = inputs[item.role]
        if isinstance(item, Binding):
            schema = app.store.revisions.get(item.ref).snapshot.schema
            minimum = maximum = 1
        else:
            upstream = outputs[item.step][item.output]
            schema = upstream.schema
            for field in ("semantics", "shape"):
                expected, actual = getattr(port, field), getattr(upstream, field)
                if expected is not None and actual is not None and expected != actual:
                    raise ValueError(f"Incompatible {field} for {step.run_id}.{port.role}")
            minimum, maximum = upstream.minimum, upstream.maximum
            dependencies.append(item.step)
        if schema != port.schema:
            raise ValueError(f"Incompatible workflow link for {step.run_id}.{port.role}")
        low, high = bounds[port.role]
        bounds[port.role] = [low + minimum, None if high is None or maximum is None else high + maximum]
    for port in contract.inputs:
        low, high = bounds[port.role]
        if (high is not None and high < port.minimum) or (port.maximum is not None and low > port.maximum):
            raise ValueError(f"Unsatisfiable input count for {step.run_id}.{port.role}")
    outputs[step.run_id] = {p.role: p for p in contract.outputs}
    return tuple(dict.fromkeys(dependencies))


def compose_scientific(app, project_id, steps, *, validation=ValidationPolicy.REQUIRED, resume=False):
    """Build a workflow. Each successful step publishes one atomic run."""
    app.store.current(project_id)
    outputs = {}
    actions = []

    restored = {}
    receipts = []

    def action(step):
        def invoke(previous):
            bindings = _resolve_inputs(step, previous)
            change = app.runtime.prepare(project_id, step.run_id, step.selection, bindings,
                                         step.parameters, validation=validation,
                                         cancelled=lambda: workflow.tasks.get(step.run_id).status != Status.RUNNING,
                                         timeout=step.timeout, adapter=step.adapter,
                                         partial=lambda value: workflow.tasks.report_preview(step.run_id, value),
                                         progress=lambda value: workflow.tasks.report(step.run_id, value))
            results = change.run.outputs
            if step.select_outputs:
                change = replace(change, select=tuple(b.ref for b in results))
            # Handlers and structural or scientific validators may cancel the task.
            if workflow.tasks.get(step.run_id).status is not Status.RUNNING:
                return ()
            @contextmanager
            def still_running():
                if workflow.tasks.get(step.run_id).status is not Status.RUNNING:
                    raise CancelledError()
                yield

            app.commands._apply_checked(step.run_id, change, still_running)
            return results
        return invoke

    for step in steps:
        if type(step) is not ScientificStep:
            raise TypeError("Expected a ScientificStep.")
        ref = step.selection.capability.contract
        contract = app.contracts.get(ref.operation_id, ref.version)
        receipt = app.commands.accepted_change(step.run_id) if resume else None
        if receipt is None and app.plugins.select(step.selection.capability) != step.selection:
            raise ValueError("Selected release is no longer installed.")
        dependencies = _check_links(app, step, contract, outputs)
        if receipt is not None:
            run = receipt.run
            if (run is None or run.run_id != step.run_id or receipt.expected.project_id != project_id
                    or run.release != step.selection.release or run.method != step.selection.capability.method
                    or run.contract != ref or (run.prepared_parameters or run.parameters) != step.parameters
                    or not all(dep in restored for dep in dependencies)
                    or run.inputs != _resolve_inputs(step, restored)
                    or receipt.select != (tuple(b.ref for b in run.outputs) if step.select_outputs else ())):
                raise ValueError(f"Workflow step conflicts with accepted command: {step.run_id}")
            receipts.append(run)
            restored[step.run_id] = run.outputs
        actions.append(Step(step.run_id, dependencies, action(step)))
    workflow = Workflow(actions)
    # A receipt is history, not a grant. Validate the entire prefix before
    # exposing even one completed task. No installed handler is needed for it.
    with app.permissions._lock:
        for run in receipts:
            app.permissions._require_method(run.release, run.contract, run.inputs)
        for task_id, result in restored.items():
            workflow.tasks.start(task_id)
            workflow.tasks.finish(task_id)
            workflow._results[task_id] = result
    return workflow
