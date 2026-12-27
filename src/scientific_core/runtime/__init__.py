"""Synchronous host execution producing a separately acceptable project change."""

from dataclasses import dataclass, field, replace
from .context import ExecutionContext, ExecutionTimeout, current_execution, _active
from .external import ExternalRun, ExternalProcessError, NativeThreadLimit
from .diagnostics import _phase
from .adapters import DirectAdapter, PackageMethod, ProcessAdapter, RuntimeAdapter, WorkerLimits
from .worker_files import WorkerFileLimitExceeded
from enum import Enum

from ..transport import DataResolver
from ..identity import ProjectRevision
from ..lifecycle import ScopeClosed
from ..plugins import Selection
from collections.abc import Callable
from ..schema import SchemaRegistry, ValidationStatus
from ..contracts import ContractData
from ..project import ProjectChange
from ..provenance import Binding, ExecutionDetails, ProvenanceRecord, ValueMap, validate_layouts
from ..revisions import ExternalSnapshot, ObjectRevision, Snapshot


def report_progress(fraction: float) -> None:
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("Expected progress between zero and one.")
    context = _active.get()
    if context is not None:
        context.report(fraction)


class _ResultView:
    def __init__(self, history, outputs):
        self.history = history
        self.outputs = {revision.ref: revision for revision in outputs}

    def get(self, ref):
        if ref in self.outputs:
            return self.outputs[ref]
        return self.history.get(ref)


class ValidationPolicy(Enum):
    AVAILABLE = "available"
    REQUIRED = "required"


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    outputs: tuple[tuple[str, ObjectRevision], ...]
    effective_parameters: Snapshot
    details: ExecutionDetails | None = None
    value_maps: tuple[ValueMap, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if type(self.value_maps) is not tuple or any(type(m) is not ValueMap for m in self.value_maps):
            raise TypeError("Expected immutable value mappings.")
        if type(self.effective_parameters) is not Snapshot:
            raise TypeError("Expected an effective parameter snapshot.")
        if self.details is not None and type(self.details) is not ExecutionDetails:
            raise TypeError("Expected execution details.")
        if type(self.outputs) is not tuple:
            raise TypeError("Expected immutable output pairs.")
        for pair in self.outputs:
            if type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not ObjectRevision:
                raise TypeError("Expected a role and an immutable output revision.")


@dataclass(frozen=True, slots=True)
class Invocation:
    expected: ProjectRevision
    run_id: str
    selection: Selection
    data: ContractData
    values: tuple
    requested_parameters: Snapshot | None
    validation: ValidationPolicy
    executor: RuntimeAdapter
    handler: Callable

    def execute(self, *, progress=None, partial=None, cancelled=None, timeout=None):
        parent = _active.get()
        if parent is not None and progress is None:
            progress = parent.report
        context = ExecutionContext(cancelled=cancelled, progress=progress, partial=partial, timeout=timeout, parent=parent)
        return self._execute(context)

    def _execute(self, context):
        context.checkpoint()
        with _phase("method"):
            returned = self.executor.invoke(self.handler, self.values, self.data.parameters, context)
        context.checkpoint()
        return InvocationResult(self, returned, context.warnings)


@dataclass(frozen=True, slots=True)
class InvocationResult:
    request: Invocation
    returned: object
    warnings: tuple


class LocalRuntime:
    def __init__(self, store, contracts, plugins, schemas=None, resolver: DataResolver | None = None):
        self.store = store
        self.resolver = resolver
        self.contracts = contracts
        self.plugins = plugins
        self.schemas = SchemaRegistry() if schemas is None else schemas
        self._closed = False

    def close(self):
        """Stop accepting local invocations and results for this application."""
        self._closed = True

    def _require_open(self):
        if self._closed:
            raise ScopeClosed("Runtime session is closed.")

    def _verify_content(self, revisions, blobs):
        """Verify primary payloads and the exact side revisions of each grid once."""
        from ..data import ArrayCatalog
        from ..data.grids import _check_grid_revisions
        from ..transport.chunks import _verify_live
        resolver = self.resolver
        if isinstance(resolver, ArrayCatalog):
            _check_grid_revisions(resolver, revisions, self.store.revisions._revisions, blobs=blobs)
        if blobs and resolver is None:
            raise ValueError("External content requires a resolver.")
        for blob in blobs:
            _verify_live(resolver, blob)
        if blobs and self.resolver is not resolver:
            raise ValueError("Storage changed during validation.")

    def _validate(self, snapshots, policy, *, regions=(), revisions=()):
        if type(policy) is not ValidationPolicy:
            raise TypeError("Expected a ValidationPolicy.")
        # Region readers verify their primary slices separately. Side arrays
        # are independent inputs even if also supplied as a sliced primary.
        blobs = {s.content for i, (_, s) in enumerate(snapshots)
                 if isinstance(s, ExternalSnapshot) and i not in regions}
        if blobs or revisions:
            self._verify_content({r.ref: r for r in revisions}, blobs)
        for role, snapshot in snapshots:
            status = self.schemas.validate(snapshot)
            if status is ValidationStatus.VALID:
                continue
            if policy is ValidationPolicy.AVAILABLE and status in (
                ValidationStatus.UNKNOWN_SCHEMA, ValidationStatus.VALIDATOR_UNAVAILABLE
            ):
                continue
            raise ValueError(f"{role}: {snapshot.schema}: {status.value}")

    def prepare(self, project_id, run_id, capability, inputs, parameters, *, requested_parameters=None,
                validation=ValidationPolicy.AVAILABLE, progress=None, partial=None, cancelled=None, timeout=None, adapter=None):
        parent = _active.get()
        if parent is not None and progress is None:
            progress = parent.report
        context = ExecutionContext(cancelled=cancelled, progress=progress, partial=partial, timeout=timeout, parent=parent)
        context.checkpoint()
        request = self.capture(project_id, run_id, capability, inputs, parameters,
                               requested_parameters=requested_parameters, validation=validation, adapter=adapter)
        result = request._execute(context)
        change = self.finish(result)
        context.checkpoint()
        return change

    def capture(self, project_id, run_id, capability, inputs, parameters, *, requested_parameters=None,
                validation=ValidationPolicy.AVAILABLE, adapter=None):
        with _phase("input"):
            return self._capture(project_id, run_id, capability, inputs, parameters,
                                 requested_parameters, validation, adapter)

    def prepare_slices(self, project_id, run_id, capability, inputs, parameters, *, requested_parameters=None,
                       validation=ValidationPolicy.AVAILABLE, progress=None, partial=None, cancelled=None, timeout=None):
        """Check declared array regions and run a trusted direct method. Acceptance is separate."""
        from .regions import prepare_slices
        parent = _active.get()
        if parent is not None and progress is None:
            progress = parent.report
        context = ExecutionContext(cancelled=cancelled, progress=progress, partial=partial, timeout=timeout, parent=parent)
        with context.activate():
            return prepare_slices(self, context, project_id, run_id, capability, tuple(inputs), parameters,
                                  requested_parameters, validation)

    def _capture(self, project_id, run_id, capability, inputs, parameters,
                 requested_parameters, validation, adapter, *, regions=()):
        self._require_open()
        expected = self.store.current(project_id).revision
        if type(parameters) is not Snapshot:
            raise TypeError("Expected an effective parameter snapshot.")
        data = ContractData(tuple(inputs), parameters=parameters)
        selection, handler = self.plugins.bind(capability, data.inputs)
        capability = selection.capability
        contract = self.contracts.get(capability.contract.operation_id, capability.contract.version)
        if not any(port.maximum != 0 for port in contract.outputs):
            raise ValueError("Scientific execution requires an output port; use an action for a diagnostic.")
        values = tuple((b.role, self.store.revisions.get(b.ref)) for b in data.inputs)
        from ..data.semantics import _require
        _require(self.contracts.array_issues(capability.contract, data, self.store.revisions, resolver=self.resolver))
        self._validate([(role, rev.snapshot) for role, rev in values] + [("parameters", parameters)],
                       validation, regions=regions, revisions=[r for _, r in values])
        self.contracts._require_valid(capability.contract, data, self.store.revisions,
                                      provenance=self.store.provenance, resolver=self.resolver)
        executor = DirectAdapter() if adapter is None else adapter
        if isinstance(executor, ProcessAdapter):
            package = self.plugins.package_for(selection)
            if package is not None:
                handler = PackageMethod(selection, package)
        return Invocation(expected, run_id, selection, data, values, requested_parameters, validation, executor, handler)

    def finish(self, result, *, cancelled=None):
        with _phase("output"):
            return self._finish(result, cancelled)

    def _finish(self, result, cancelled):
        self._require_open()
        context = ExecutionContext(cancelled=cancelled)
        context.checkpoint()
        request = result.request
        selection = request.selection
        capability = selection.capability
        data = request.data
        parameters = data.parameters
        validation = request.validation
        returned = result.returned
        effective = parameters
        details = prepared = None
        if isinstance(returned, ExecutionOutcome):
            results = returned.outputs
            effective = returned.effective_parameters
            details = returned.details
            prepared = parameters
        else:
            results = tuple(returned)
        if result.warnings:
            details = details or ExecutionDetails()
            details = replace(details, warnings=details.warnings + result.warnings)
        if prepared is not None:
            self._validate([("effective parameters", effective)], validation)
        bindings, revisions = [], []
        for role, revision in results:
            if type(revision) is not ObjectRevision:
                raise TypeError("Expected an immutable output revision.")
            revisions.append(revision)
            bindings.append(Binding(role, revision.ref))
        complete = ContractData(data.inputs, tuple(bindings), effective)
        view = _ResultView(self.store.revisions, revisions)
        from ..data.semantics import _require
        _require(self.contracts.array_issues(capability.contract, complete, view, resolver=self.resolver))
        self._validate([(b.role, r.snapshot) for b, r in zip(bindings, revisions)], validation,
                       revisions=revisions)
        self.store.revisions._prepare(tuple(revisions))
        self.contracts._require_valid(capability.contract, complete, view,
                                      provenance=self.store.provenance, resolver=self.resolver)
        run = ProvenanceRecord(request.run_id, capability.method, complete.inputs, complete.outputs,
                               effective, request.requested_parameters, capability.contract, selection.release,
                               prepared_parameters=prepared, details=details, namespace=self.store.namespace,
                               value_maps=returned.value_maps if isinstance(returned, ExecutionOutcome) else ())
        validate_layouts(run, view.get, self.resolver)
        context.checkpoint()
        return ProjectChange(request.expected, revisions=tuple(revisions), run=run)
