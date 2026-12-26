"""Immutable descriptions of computations and a single-writer run history."""

from dataclasses import dataclass, field, replace
from .values import IndexRegion, ValueMap, ValueOrigin, ValueDependency, _validate_maps, validate_layouts

from ..identity import NamespaceId, ContractRef, ContentFingerprint, RevisionRef
from ..identity.keys import _check_identifier
from ..release import Release
from ..revisions import RevisionHistory, Snapshot


@dataclass(frozen=True, slots=True)
class MethodIdentity:
    method_id: str
    implementation_id: str
    version: str
    digest: ContentFingerprint | None = None

    def __post_init__(self):
        _check_identifier(self.method_id, "Method ID")
        _check_identifier(self.implementation_id, "Implementation ID")
        _check_identifier(self.version, "Implementation version")
        if self.digest is not None and type(self.digest) is not ContentFingerprint:
            raise TypeError("Implementation digest must be a ContentFingerprint.")


@dataclass(frozen=True, slots=True)
class Binding:
    role: str
    ref: RevisionRef

    def __post_init__(self):
        _check_identifier(self.role, "Binding role")
        if type(self.ref) is not RevisionRef:
            raise TypeError("Bindings must identify a revision.")


@dataclass(frozen=True, slots=True)
class ExecutionDetails:
    """Observations reported by the running adapter, independent of host identity."""
    backend: str | None = None
    backend_version: str | None = None
    warnings: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def __post_init__(self):
        for label in (self.backend, self.backend_version):
            if label is not None and (type(label) is not str or not label.strip()):
                raise ValueError("Expected a nonempty backend label.")
        if self.backend_version is not None and self.backend is None:
            raise ValueError("A backend version requires a backend name.")
        for messages in (self.warnings, self.reasons):
            if type(messages) is not tuple or any(type(m) is not str or not m.strip() for m in messages):
                raise TypeError("Expected immutable diagnostic messages.")


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    run_id: str
    method: MethodIdentity
    inputs: tuple[Binding, ...]
    outputs: tuple[Binding, ...]
    parameters: Snapshot
    requested_parameters: Snapshot | None = None
    contract: ContractRef | None = None
    release: Release | None = None
    prepared_parameters: Snapshot | None = None
    details: ExecutionDetails | None = None

    namespace: NamespaceId | None = None
    value_maps: tuple[ValueMap, ...] = field(default=(), kw_only=True)

    @property
    def effective_parameters(self) -> Snapshot | None:
        """Values explicitly attested by an ExecutionOutcome."""
        return self.parameters if self.prepared_parameters is not None else None

    def __post_init__(self):
        if self.prepared_parameters is not None and type(self.prepared_parameters) is not Snapshot:
            raise TypeError("Expected prepared parameter snapshot.")
        if self.details is not None and type(self.details) is not ExecutionDetails:
            raise TypeError("Expected execution details.")
        if self.release is not None and type(self.release) is not Release:
            raise TypeError("Expected an exact release.")
        if self.contract is not None and type(self.contract) is not ContractRef:
            raise TypeError("Expected an exact ContractRef.")
        _check_identifier(self.run_id, "Run ID")
        if self.namespace is not None and type(self.namespace) is not NamespaceId:
            raise TypeError("Expected a run namespace.")
        if type(self.method) is not MethodIdentity:
            raise TypeError("A run requires a method identity.")
        if type(self.parameters) is not Snapshot:
            raise TypeError("A run requires a snapshot of effective parameters.")
        if self.requested_parameters is not None and type(self.requested_parameters) is not Snapshot:
            raise TypeError("Requested parameters must be a snapshot.")
        for bindings in (self.inputs, self.outputs):
            if type(bindings) is not tuple or any(type(item) is not Binding for item in bindings):
                raise TypeError("Run bindings must be a tuple of Binding values.")
            if len(set(bindings)) != len(bindings):
                raise ValueError("Duplicate role and revision binding.")
        output_refs = {item.ref for item in self.outputs}
        if not output_refs or len(output_refs) != len(self.outputs):
            raise ValueError("A run requires one or more distinct output revisions.")
        if any(item.ref in output_refs for item in self.inputs):
            raise ValueError("A revision cannot be both an input and an output.")
        _validate_maps(self)


class ProvenanceHistory:
    """Append completed runs against one append-only revision history."""

    def __init__(self, revisions: RevisionHistory):
        if not isinstance(revisions, RevisionHistory):
            raise TypeError("Provenance requires a revision history.")
        self._revisions = revisions
        self._runs: dict[tuple, ProvenanceRecord] = {}
        self._ordered_edges = True
        self._producers: dict[RevisionRef, tuple] = {}
        self._array_shapes = {}

    def get(self, run_id: str, *, namespace=None) -> ProvenanceRecord:
        return self._runs[namespace, run_id]

    def entries(self) -> tuple[ProvenanceRecord, ...]:
        return tuple(self._runs.values())

    def producer(self, ref: RevisionRef) -> ProvenanceRecord:
        return self._runs[self._producers[ref]]

    def _shared(self, record, pending):
        fields = {}
        for field in ("parameters", "requested_parameters", "prepared_parameters"):
            value = getattr(record, field)
            canonical = self._revisions._parameter(value, pending)
            if canonical is not value:
                fields[field] = canonical
        return replace(record, **fields) if fields else record

    def append(self, record: ProvenanceRecord) -> None:
        producers = self._prepare(record, self._revisions.get)
        record = self._shared(record, {})
        account = self._revisions._memory
        if account is None:
            self._commit(record, producers)
        else:
            with account.stage((), (record,)):
                self._commit(record, producers)

    @staticmethod
    def _forward(record, ordinal):
        return max((ordinal(b.ref) for b in record.inputs), default=-1) < min(
            ordinal(b.ref) for b in record.outputs)

    def _prepare(self, record, resolve_revision, ordinal=None):
        if type(record) is not ProvenanceRecord:
            raise TypeError("Expected a ProvenanceRecord.")
        if self._revisions.require_namespace and record.namespace is None:
            raise ValueError("Named stores require a run namespace.")
        if (record.namespace, record.run_id) in self._runs:
            raise ValueError("Run ID already registered.")
        for binding in record.inputs + record.outputs:
            resolve_revision(binding.ref)
        if record.value_maps:
            validate_layouts(record, resolve_revision)
            for ref, shape in _validate_maps(record).items():
                if self._array_shapes.get(ref, shape) != shape:
                    raise ValueError("Conflicting array shapes across runs.")
        outputs = {item.ref for item in record.outputs}
        if any(ref in self._producers for ref in outputs):
            raise ValueError("An output revision already has a producing run.")

        # Parents always precede their children. While producer edges also
        # increase append order, a new forward edge cannot close a cycle.
        if self._ordered_edges and self._forward(record, ordinal or self._revisions._ordinal.__getitem__):
            return dict.fromkeys(outputs, (record.namespace, record.run_id))

        # Runs may arrive out of order. An output cannot be its own ancestor.
        pending = [item.ref for item in record.inputs]
        visited_refs = set()
        visited_runs = set()
        while pending:
            ref = pending.pop()
            if ref in outputs:
                raise ValueError("Run dependencies would form a cycle.")
            if ref in visited_refs:
                continue
            visited_refs.add(ref)
            pending.extend(resolve_revision(ref).parents)
            run_id = self._producers.get(ref)
            if run_id is not None and run_id not in visited_runs:
                visited_runs.add(run_id)
                pending.extend(item.ref for item in self._runs[run_id].inputs)

        return dict.fromkeys(outputs, (record.namespace, record.run_id))

    def _commit(self, record, producers):
        for parameter in (record.parameters, record.requested_parameters, record.prepared_parameters):
            if parameter is not None:
                self._revisions._parameters.setdefault(parameter.fingerprint, parameter)
        if self._ordered_edges:
            self._ordered_edges = self._forward(record, self._revisions._ordinal.__getitem__)
        self._runs[record.namespace, record.run_id] = record
        self._producers.update(producers)
        if record.value_maps:
            self._array_shapes.update(_validate_maps(record))
