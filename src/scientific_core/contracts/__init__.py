"""Discover immutable, versioned operation signatures."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from collections.abc import Mapping
from sys import maxsize
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data import ScientificDataDescriptor

from ..identity import ContractRef, RevisionRef, SchemaRef
from ..provenance import Binding
from ..revisions import ObjectRevision, RevisionHistory, Snapshot
from ..identity.keys import _check_identifier


RELATION_KINDS = ("same_run", "same_revision", "same_object", "same_content", "same_count")


@dataclass(frozen=True, slots=True)
class InputRelation:
    """A closed, declarative predicate over the bindings of two input roles."""
    kind: str
    left: str
    right: str

    def __post_init__(self):
        if type(self.kind) is not str or self.kind not in RELATION_KINDS:
            raise ValueError("Unknown input relation.")
        _check_identifier(self.left, "Left role")
        _check_identifier(self.right, "Right role")
        if self.left == self.right:
            raise ValueError("A relation needs two distinct roles.")


@dataclass(frozen=True, slots=True)
class RelationIssue:
    relation: InputRelation
    code: str

    def __str__(self):
        item = self.relation
        return f"relation.{self.code}: {item.kind}({item.left},{item.right})"


def _relation_error(relation, left, right, revisions, provenance):
    kind = relation.kind
    if kind == "same_count":
        return None if len(left) == len(right) else "count_mismatch"
    if not left or not right:
        return "missing_role"
    try:
        bound = {ref: revisions.get(ref) for ref in (*left, *right)}
    except KeyError:
        return "missing_revision"
    if kind == "same_run":
        if provenance is None:
            return "missing_provenance"
        try:
            runs = [provenance.producer(ref) for ref in bound]
        except KeyError:
            return "missing_producer"
        if len({(run.namespace, run.run_id) for run in runs}) != 1:
            return "different_runs"
        return None
    if len(left) != len(right):
        return "count_mismatch"
    def key(ref):
        if kind == "same_revision":
            return ref
        if kind == "same_object":
            return ref.object_id
        snapshot = bound[ref].snapshot
        return snapshot.fingerprint if type(snapshot) is Snapshot else snapshot.content.fingerprint
    return None if all(key(a) == key(b) for a, b in zip(left, right)) else "mismatch"


@dataclass(frozen=True, slots=True)
class Port:
    role: str
    schema: SchemaRef
    minimum: int = 1
    maximum: int | None = 1
    semantics: "ScientificDataDescriptor | None" = field(default=None, kw_only=True)
    shape: tuple[int, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.minimum) is not int or self.minimum < 0:
            raise ValueError("Invalid minimum port count.")
        if self.maximum is not None and (type(self.maximum) is not int or self.maximum < self.minimum):
            raise ValueError("Invalid maximum port count.")
        _check_identifier(self.role, "Port role")
        if type(self.schema) is not SchemaRef:
            raise TypeError("Expected an exact SchemaRef.")
        if self.semantics is not None:
            from ..data import ScientificDataDescriptor
            if type(self.semantics) is not ScientificDataDescriptor:
                raise TypeError("Expected scientific array semantics.")
        if self.shape is not None and (
                type(self.shape) is not tuple or not 1 <= len(self.shape) <= 32
                or any(type(n) is not int or not 0 <= n <= maxsize for n in self.shape)
                or self.semantics is not None and len(self.shape) != len(self.semantics.axes)):
            raise ValueError("Invalid array port shape or rank.")


@dataclass(frozen=True, slots=True)
class OperationContract:
    operation_id: str
    version: int
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    description: str = ""
    parameters: SchemaRef | None = None
    input_rules: tuple[str, ...] = ()
    result_rules: tuple[str, ...] = ()
    relations: tuple[InputRelation, ...] = ()

    @property
    def ref(self) -> ContractRef:
        return ContractRef(self.operation_id, self.version)

    def __post_init__(self):
        ContractRef(self.operation_id, self.version)
        if type(self.description) is not str:
            raise TypeError("Expected a text description.")
        if self.parameters is not None and type(self.parameters) is not SchemaRef:
            raise TypeError("Expected an exact parameter schema.")
        for rules in (self.input_rules, self.result_rules):
            if type(rules) is not tuple:
                raise TypeError("Expected immutable rule IDs.")
            for rule in rules:
                _check_identifier(rule, "Rule ID")
            if len(set(rules)) != len(rules):
                raise ValueError("Duplicate rule ID.")
        for ports in (self.inputs, self.outputs):
            if type(ports) is not tuple or any(type(port) is not Port for port in ports):
                raise TypeError("Expected a tuple of ports.")
            if len({port.role for port in ports}) != len(ports):
                raise ValueError("Each role must be unique within its direction.")
        if type(self.relations) is not tuple or any(type(r) is not InputRelation for r in self.relations):
            raise TypeError("Expected an immutable tuple of input relations.")
        roles = {port.role for port in self.inputs if port.maximum != 0}
        seen = set()
        for relation in self.relations:
            pair = frozenset((relation.left, relation.right))
            key = relation.kind, pair
            if not pair <= roles or key in seen:
                raise ValueError("Unknown, disabled or duplicate relation roles.")
            seen.add(key)


@dataclass(frozen=True, slots=True)
class ContractData:
    inputs: tuple[Binding, ...]
    outputs: tuple[Binding, ...] | None = None
    parameters: Snapshot | None = None

    _bound: Mapping[RevisionRef, ObjectRevision] = field(init=False, repr=False, compare=False,
                                                          default_factory=lambda: MappingProxyType({}))

    def resolve(self, ref: RevisionRef) -> ObjectRevision:
        """Read an immutable bound revision within an explicit rule check."""
        return self._bound[ref]

    def __post_init__(self):
        for bindings in (self.inputs,) if self.outputs is None else (self.inputs, self.outputs):
            if type(bindings) is not tuple or any(type(b) is not Binding for b in bindings):
                raise TypeError("Expected immutable bindings.")
        if self.parameters is not None and type(self.parameters) is not Snapshot:
            raise TypeError("Expected a parameter snapshot.")


def _check_ports(ports, bindings, revisions, direction):
    errors = []
    by_role = {port.role: port for port in ports}
    counts = Counter(b.role for b in bindings)
    if len(set(bindings)) != len(bindings):
        errors.append(f"{direction}: duplicate binding")
    for binding in bindings:
        port = by_role.get(binding.role)
        if port is None:
            errors.append(f"{direction}: unknown role {binding.role}")
            continue
        try:
            snapshot = revisions.get(binding.ref).snapshot
        except KeyError:
            errors.append(f"{direction}: missing revision {binding.ref}")
            continue
        if snapshot.schema != port.schema:
            errors.append(f"{direction}: incompatible schema for {port.role}")
    for port in ports:
        count = counts[port.role]
        if count < port.minimum or (port.maximum is not None and count > port.maximum):
            errors.append(f"{direction}: invalid count for {port.role}")
    return errors


@dataclass(frozen=True, slots=True)
class ContractIssue:
    code: str
    direction: str | None = None
    role: str | None = None


@dataclass(frozen=True, slots=True)
class ContractCompatibility:
    base: ContractRef
    candidate: ContractRef
    issues: tuple[ContractIssue, ...]

    @property
    def compatible(self):
        return not self.issues


class ContractRegistry:
    def __init__(self):
        self._rules: dict[tuple[ContractRef, str], Callable[[ContractData], bool]] = {}
        self._contracts: dict[tuple[str, int], OperationContract] = {}

    def register(self, contract: OperationContract) -> None:
        if type(contract) is not OperationContract:
            raise TypeError("Expected an OperationContract.")
        key = (contract.operation_id, contract.version)
        if self._contracts.setdefault(key, contract) != contract:
            raise ValueError("Conflicting operation contract.")

    def compare(self, base: ContractRef, candidate: OperationContract | ContractRef) -> ContractCompatibility:
        """Check exact equality or a conservative structural extension, without registration."""
        if type(candidate) is ContractRef:
            candidate = self.get(candidate.operation_id, candidate.version)
        if type(base) is not ContractRef or type(candidate) is not OperationContract:
            raise TypeError("Expected a base reference and candidate operation contract.")
        previous = self.get(base.operation_id, base.version)
        issues = []
        if candidate.operation_id != base.operation_id:
            issues.append(ContractIssue("different_operation"))
        if candidate.version < base.version:
            issues.append(ContractIssue("older_version"))
        registered = self._contracts.get((candidate.operation_id, candidate.version))
        if registered is not None and candidate != registered:
            issues.append(ContractIssue("version_conflict"))
        for field_name in ("parameters", "input_rules", "result_rules", "relations"):
            if getattr(candidate, field_name) != getattr(previous, field_name):
                issues.append(ContractIssue(field_name + "_changed"))
        for direction in ("inputs", "outputs"):
            original, extended = getattr(previous, direction), getattr(candidate, direction)
            for index, port in enumerate(original):
                if index >= len(extended):
                    issues.append(ContractIssue("removed_port", direction, port.role))
                    continue
                new = extended[index]
                if new.role != port.role:
                    issues.append(ContractIssue("role_changed", direction, port.role))
                if new.schema != port.schema:
                    issues.append(ContractIssue("schema_changed", direction, port.role))
                for name in ("shape", "semantics"):
                    if getattr(new, name) != getattr(port, name):
                        issues.append(ContractIssue(name + "_changed", direction, port.role))
                if (new.minimum, new.maximum) != (port.minimum, port.maximum):
                    issues.append(ContractIssue("count_changed", direction, port.role))
            for port in extended[len(original):]:
                if port.minimum:
                    issues.append(ContractIssue("required_port", direction, port.role))
        return ContractCompatibility(base, candidate.ref, tuple(issues))

    def register_extension(self, base: ContractRef, candidate: OperationContract) -> None:
        """Register a conservative extension while preserving the original signature."""
        if type(candidate) is not OperationContract:
            raise TypeError("Expected a candidate operation contract.")
        report = self.compare(base, candidate)
        if report.issues:
            raise ValueError(report.issues)
        if candidate.version <= base.version:
            raise ValueError("An extension needs a higher version of the same operation.")
        self.register(candidate)

    def missing_rules(self, ref: ContractRef) -> tuple[str, ...]:
        """List unbound declarations without invoking project or provider code."""
        contract = self.get(ref.operation_id, ref.version)
        names = dict.fromkeys(contract.input_rules + contract.result_rules)
        return tuple(name for name in names if (ref, name) not in self._rules)

    def get(self, operation_id: str, version: int) -> OperationContract:
        if type(version) is not int:
            raise TypeError("Expected an integer contract version.")
        return self._contracts[operation_id, version]

    def discover(self, *, accepts: SchemaRef | None = None,
                 produces: SchemaRef | None = None) -> tuple[OperationContract, ...]:
        """Match exact versions across declared input and output ports."""
        matches = []
        for key in sorted(self._contracts):
            contract = self._contracts[key]
            if accepts is not None and all(port.maximum == 0 or port.schema != accepts for port in contract.inputs):
                continue
            if produces is not None and all(port.maximum == 0 or port.schema != produces for port in contract.outputs):
                continue
            matches.append(contract)
        return tuple(matches)

    def catalog(self) -> list[dict]:
        rows = [asdict(contract) for contract in self.discover()]
        for row in rows:
            for port in (*row["inputs"], *row["outputs"]):
                for name in ("semantics", "shape"):
                    if port[name] is None:
                        del port[name]
            if not row["relations"]:
                del row["relations"]  # Keep older descriptors consumable by existing authors.
        return rows

    def register_rule(self, ref: ContractRef, name: str, check: Callable[[ContractData], bool]) -> None:
        contract = self.get(ref.operation_id, ref.version)
        if name not in contract.input_rules + contract.result_rules:
            raise ValueError("Rule is not declared by this contract.")
        if not callable(check):
            raise TypeError("Expected a callable rule.")
        if self._rules.setdefault((ref, name), check) is not check:
            raise ValueError("Conflicting rule implementation.")

    def relation_issues(self, ref, inputs, revisions, *, provenance=None) -> tuple[RelationIssue, ...]:
        """Check declared relations only, without invoking host rules or methods."""
        contract = self.get(ref.operation_id, ref.version)
        if not contract.relations:
            return ()
        groups = {}
        for item in inputs:
            if type(item) is not Binding:
                raise TypeError("Expected input bindings.")
            groups.setdefault(item.role, []).append(item.ref)
        issues = []
        for relation in contract.relations:
            reason = _relation_error(relation, groups.get(relation.left, ()), groups.get(relation.right, ()),
                                     revisions, provenance)
            if reason:
                issues.append(RelationIssue(relation, reason))
        return tuple(issues)

    def array_issues(self, ref, data, revisions, *, resolver=None):
        """Check exact declarations for every constrained input and supplied output."""
        from ..data.semantics import _port_issues
        contract = self.get(ref.operation_id, ref.version)
        return (*_port_issues(contract.inputs, data.inputs, revisions, resolver, "input"),
                *_port_issues(contract.outputs, data.outputs or (), revisions, resolver, "output"))

    def _require_valid(self, ref, data, revisions, *, provenance, resolver):
        """One rejection policy for execution, reuse and publication."""
        errors = self.check(ref, data, revisions, provenance=provenance, resolver=resolver)
        if errors:
            raise ValueError(errors)

    def check(self, ref: ContractRef, data: ContractData, revisions: RevisionHistory, *,
              provenance=None, resolver=None) -> tuple[str, ...]:
        """Empty diagnostics mean the supplied stage satisfies this contract."""
        contract = self.get(ref.operation_id, ref.version)
        errors = _check_ports(contract.inputs, data.inputs, revisions, "input")
        if contract.parameters is not None:
            if data.parameters is None or data.parameters.schema != contract.parameters:
                errors.append("Missing or incompatible parameter schema")
        rules = contract.input_rules
        if data.outputs is not None:
            errors.extend(_check_ports(contract.outputs, data.outputs, revisions, "output"))
            rules += contract.result_rules
        if errors:
            return tuple(errors)
        issues = self.array_issues(ref, data, revisions, resolver=resolver)
        if issues:
            return tuple(f"array.{i.field}: {i.direction} {i.role}[{i.index}], axis {i.axis}" for i in issues)
        if contract.relations:
            issues = self.relation_issues(ref, data.inputs, revisions, provenance=provenance)
            if issues:
                return tuple(map(str, issues))
        if rules:
            data = replace(data)
            bound = {b.ref: revisions.get(b.ref) for b in data.inputs + (data.outputs or ())}
            object.__setattr__(data, "_bound", MappingProxyType(bound))
        for name in dict.fromkeys(rules):
            check = self._rules.get((ref, name))
            if check is None:
                errors.append(f"Unavailable rule: {name}")
                continue
            try:
                accepted = check(data)
            except Exception:
                errors.append(f"Rule failed: {name}")
                continue
            if type(accepted) is not bool:
                errors.append(f"Invalid rule response: {name}")
            elif not accepted:
                errors.append(f"Rule rejected data: {name}")
        return tuple(errors)
