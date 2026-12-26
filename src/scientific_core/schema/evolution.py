"""Owner-reviewed schema evolution for a local single-writer project."""

from collections import defaultdict, deque
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from weakref import WeakKeyDictionary

from ..identity import ContractRef, ProjectRevision, RevisionRef, SchemaRef
from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..project import ProjectConflict, ProjectState
from ..provenance import Binding, ProvenanceRecord
from ..release import Release
from ..revisions import ExternalSnapshot, ObjectRevision, Snapshot
from ..runtime import LocalRuntime
from ..runtime.context import ExecutionContext, _active
from ..transport.chunks import _verify_live


@dataclass(frozen=True, slots=True)
class MigrationIssue:
    code: str
    ref: RevisionRef | None = None
    schema: SchemaRef | None = None
    contract: ContractRef | None = None
    alternatives: tuple[tuple[ContractRef, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class MigrationStep:
    original: RevisionRef
    source: SchemaRef
    target: SchemaRef
    selection: Selection
    releases: tuple[Release, ...]
    parameters: SchemaRef | None
    deferred_read: bool


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class MigrationPlan:
    expected: ProjectRevision
    targets: tuple[SchemaRef, ...]
    steps: tuple[MigrationStep, ...]
    unchanged: tuple[RevisionRef, ...]
    issues: tuple[MigrationIssue, ...]

    @property
    def ready(self):
        return not self.issues

    def describe(self):
        """Detached SDK data. A description cannot authorize or resume a plan."""
        return dict(asdict(self), ready=self.ready)


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class MigrationPreview:
    plan: MigrationPlan
    command_ids: tuple[str, ...]
    outputs: tuple[ObjectRevision, ...]
    runs: tuple[ProvenanceRecord, ...]
    result: ProjectState


class MigrationBlocked(ValueError):
    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__(", ".join(issue.code for issue in self.issues))


class MigrationStepError(ValueError):
    """Validation failure whose location is independent of the validator's message."""

    def __init__(self, step, command_id, source, error):
        self.step = step
        self.command_id = command_id
        self.source = source
        super().__init__(f"Migration {command_id} failed validation: {error}")


def _paths(edges, start, end):
    """At most two witnesses for a shortest path. Never enumerate all routes."""
    pending = deque([start])
    distance = {start: 0}
    parents = defaultdict(list)
    while pending:
        source = pending.popleft()
        if end in distance and distance[source] >= distance[end]:
            break
        for contract in edges.get(source, ()):
            target = contract.outputs[0].schema
            depth = distance[source] + 1
            if target not in distance:
                distance[target] = depth
                pending.append(target)
            if distance[target] == depth:
                parents[target].append((source, contract.ref))
    if end not in distance:
        return ()
    result = []
    stack = [(end, iter(parents[end]))]
    trail = []
    while stack and len(result) < 2:
        node, options = stack[-1]
        if node == start:
            result.append(tuple(reversed(trail)))
        option = next(options, None)
        if option is None:
            stack.pop()
            if trail:
                trail.pop()
        else:
            source, ref = option
            trail.append(ref)
            stack.append((source, iter(parents[source])))
    return tuple(result)


def _explicit(contracts, start, end, route):
    if type(route) is not tuple or any(type(ref) is not ContractRef for ref in route):
        raise TypeError("Expected an immutable route of exact contract references.")
    current, visited = start, {start}
    for ref in route:
        contract = contracts.get(ref)
        if contract is None or contract.inputs[0].schema != current:
            return ()
        current = contract.outputs[0].schema
        if current in visited:
            return ()
        visited.add(current)
    return (route,) if current == end else ()


class ProjectMigrations:
    """Plans and previews belong to the issuing SDK session."""

    def __init__(self, runtime, commands):
        self._runtime = runtime
        self._commands = commands
        self._plans = WeakKeyDictionary()
        self._pending = WeakKeyDictionary()
        self._results = WeakKeyDictionary()

    def _close(self):
        self._pending.clear()
        self._results.clear()
        self._plans.clear()

    def plan(self, project_id, targets, *, routes=None, selections=(), keep_unknown=False):
        """Inspect the current selection. Require an unambiguous route and exact provider per hop."""
        runtime = self._runtime
        runtime._require_open()
        state = runtime.store.current(project_id)
        if type(keep_unknown) is not bool:
            raise TypeError("Expected an explicit unknown-schema policy.")
        goals, pins = {}, {}
        for target in targets:
            if type(target) is not SchemaRef or target.type_id in goals:
                raise ValueError("Expected one target schema per type.")
            goals[target.type_id] = target
        if not goals:
            raise ValueError("At least one target schema is required.")
        for choice in selections:
            if type(choice) is not Selection or choice.capability.contract in pins:
                raise ValueError("Expected one exact selection per migration contract.")
            pins[choice.capability.contract] = choice
        routes = {} if routes is None else dict(routes)
        if any(type(key) is not SchemaRef or key.type_id not in goals for key in routes):
            raise ValueError("Route keys must be source schemas of targeted types.")
        edges = defaultdict(list)
        for contract in sorted(self._contracts.values(), key=lambda c: (c.operation_id, c.version)):
            edges[contract.inputs[0].schema].append(contract)
        issues, unchanged, steps = [], [], []
        targets = tuple(goals[key] for key in sorted(goals))
        for target in targets:
            status = runtime.schemas.availability(target)
            if status != "available":
                issues.append(MigrationIssue(status, schema=target))
        paths = {}
        for ref in state.refs:
            snapshot = runtime.store.revisions.get(ref).snapshot
            source = snapshot.schema
            goal = goals.get(source.type_id)
            status = runtime.schemas.availability(source)
            if status == "unknown_schema" and (goal is not None or not keep_unknown):
                issues.append(MigrationIssue(status, ref, source))
                continue
            if goal is None or goal == source:
                unchanged.append(ref)
                continue
            if status != "available":
                issues.append(MigrationIssue(status, ref, source))
            if isinstance(snapshot, ExternalSnapshot) and runtime.resolver is None:
                issues.append(MigrationIssue("resolver_unavailable", ref, source))
            if source not in paths:
                paths[source] = (_explicit(self._contracts, source, goal, routes[source])
                                 if source in routes else _paths(edges, source, goal))
            options = paths[source]
            if not options:
                code = "invalid_route" if source in routes else "missing_path"
                issues.append(MigrationIssue(code, ref, source))
                continue
            if len(options) > 1:
                issues.append(MigrationIssue("ambiguous_path", ref, source, alternatives=options))
                continue
            for index, key in enumerate(options[0]):
                contract = self._contracts[key]
                output = contract.outputs[0].schema
                for schema in (output, contract.parameters):
                    if schema is not None and schema != goal:
                        status = runtime.schemas.availability(schema)
                        if status != "available":
                            issues.append(MigrationIssue(status, ref, schema, key))
                candidates = runtime.plugins.candidates(key, reads=() if index else (ref,))
                if key in pins:
                    candidates = tuple(c for c in candidates if c.selection == pins[key])
                if not candidates:
                    code = "selection_unavailable" if key in pins else "missing_provider"
                    issues.append(MigrationIssue(code, ref, contract=key))
                    continue
                if len(candidates) > 1:
                    issues.append(MigrationIssue("ambiguous_provider", ref, contract=key))
                    continue
                candidate, = candidates
                if candidate.missing_rules:
                    issues.append(MigrationIssue("missing_rule", ref, contract=key))
                if not candidate.execution_allowed:
                    issues.append(MigrationIssue("execute_denied", ref, contract=key))
                if candidate.unreadable:
                    issues.append(MigrationIssue("read_denied", ref, contract=key))
                steps.append(MigrationStep(ref, contract.inputs[0].schema, output, candidate.selection,
                                           candidate.releases, contract.parameters, index > 0))
        result = MigrationPlan(state.revision, targets, tuple(steps), tuple(unchanged), tuple(issues))
        self._plans[result] = runtime.plugins._registry
        return result

    def _check(self, plan):
        if type(plan) is not MigrationPlan or plan not in self._plans:
            raise ValueError("Plan belongs to a different migration session.")
        if not plan.ready:
            raise MigrationBlocked(plan.issues)
        runtime = self._runtime
        runtime._require_open()
        if runtime.store.current(plan.expected.project_id).revision != plan.expected:
            raise ProjectConflict("Project selection changed after planning.")
        if runtime.plugins._registry is not self._plans[plan]:
            raise ProjectConflict("Active provider catalog changed after planning.")
        for step in plan.steps:
            key = step.selection.capability.contract
            port = self._contracts[key].inputs[0]
            bindings = () if step.deferred_read else (Binding(port.role, step.original),)
            runtime.plugins.bind(step.selection, bindings)

    def _stamp(self):
        from ..persistence.writing import stamp
        store = self._runtime.store
        return stamp(store), store.revisions.usage().limit, len(self._commands._events)

    def _check_stage(self, plan, stamp, resolver):
        self._check(plan)
        if self._stamp() != stamp or self._runtime.resolver is not resolver:
            raise ProjectConflict("Session changed while migration results were pending.")

    def prepare_plan(self, plan, batch_id, parameters, *, cancelled=None, timeout=None, adapter=None):
        """Run exact migrations privately. Parameters are one Snapshot or a map by ContractRef."""
        if self._commands is None:
            raise RuntimeError("Project migration requires an application command session.")
        with self._commands._write_guard():
            self._check(plan)
            _check_identifier(batch_id, "Migration ID")
            runtime = self._runtime
            stamp, resolver = self._stamp(), runtime.resolver
            project_id = plan.expected.project_id
            context = ExecutionContext(cancelled=cancelled, timeout=timeout, parent=_active.get())
            ids, arguments = [], []
            for index, step in enumerate(plan.steps, start=1):
                command = f"{batch_id}:{index}"
                _check_identifier(command, "Migration command ID")
                if (command in self._commands._accepted
                        or (runtime.store.namespace, command) in runtime.store.provenance._runs):
                    raise ValueError("Migration command or run ID is already in use.")
                ids.append(command)
                key = step.selection.capability.contract
                arg = parameters.get(key) if isinstance(parameters, Mapping) else parameters
                if type(arg) is not Snapshot or step.parameters is not None and arg.schema != step.parameters:
                    raise MigrationBlocked((MigrationIssue("invalid_parameters", step.original, contract=key),))
                status = runtime.schemas.availability(arg.schema)
                if status != "available":
                    raise MigrationBlocked((MigrationIssue(status, step.original, arg.schema, key),))
                arguments.append(arg)
            context.checkpoint()
            self._check_stage(plan, stamp, resolver)
            if not plan.steps:
                preview = MigrationPreview(plan, (), (), (), runtime.store.current(project_id))
                self._pending[preview] = None, stamp, resolver
                return preview
            objects = {step.original.object_id for step in plan.steps}
            staged = self._commands._migration_branch(project_id, objects)
            worker = LocalRuntime(staged.store, runtime.contracts, runtime.plugins, runtime.schemas, runtime.resolver)
            selected, runs = {}, []
            for index, (command, step, arg) in enumerate(zip(ids, plan.steps, arguments)):
                context.checkpoint()
                if runtime.plugins._registry is not self._plans.get(plan):
                    raise ProjectConflict("Active provider catalog changed during migration.")
                source = selected.get(step.original, step.original)
                try:
                    change = self._prepare_step(worker, project_id, command, step.selection, source, arg,
                                                cancelled=cancelled, timeout=context.remaining, adapter=adapter)
                    revision, = change.revisions
                    selected[step.original] = revision.ref
                    if index + 1 == len(ids):
                        change = replace(change, select=tuple(selected.values()))
                    staged.apply(command, change)
                except ProjectConflict:
                    raise
                except ValueError as exc:
                    raise MigrationStepError(step, command, source, exc) from exc
                runs.append(change.run)
            context.checkpoint()
            self._check_stage(plan, stamp, worker.resolver)
            outputs = tuple(staged.store.revisions.get(ref) for ref in selected.values())
            preview = MigrationPreview(plan, tuple(ids), outputs, tuple(runs), staged.store.current(project_id))
            self._pending[preview] = staged, stamp, worker.resolver
            return preview

    def discard(self, preview):
        """Release unpublished staging indexes. A discarded preview cannot be accepted."""
        if not self._retire(preview):
            raise ValueError("No pending migration preview.")

    def _retire(self, preview):
        # A concurrent shutdown can already have released a failed publication.
        return self._pending.pop(preview, None) is not None

    def accept(self, preview, *, cancelled=None):
        """Commit all receipts and the final selection in memory, once, in this session."""
        with self._acceptance(preview, cancelled) as (_, publication):
            with publication():
                return preview.result

    @contextmanager
    def _acceptance(self, preview, cancelled):
        """Hold the owner slot during preparation and expose the final commit guard."""
        if type(preview) is not MigrationPreview or self._commands is None:
            raise TypeError("Expected a migration preview.")
        self._commands._require_open()
        if preview in self._results:
            yield None, nullcontext
            return
        context = ExecutionContext(cancelled=cancelled, parent=_active.get())
        with self._commands._write_guard():
            if preview not in self._pending:
                raise ValueError("Unknown or discarded migration preview.")
            staged, stamp, resolver = self._pending[preview]
            self._check_stage(preview.plan, stamp, resolver)

            @contextmanager
            def publication(lifetime=nullcontext):
                # With a journal the segment and marker have already been staged.
                # Recheck external bytes and intermediate grants as late as possible.
                seen = set()
                for run in preview.runs:
                    for binding in run.inputs + run.outputs:
                        snapshot = staged.store.revisions.get(binding.ref).snapshot
                        if isinstance(snapshot, ExternalSnapshot) and snapshot.content not in seen:
                            _verify_live(resolver, snapshot.content)
                            seen.add(snapshot.content)
                    context.checkpoint()
                with self._runtime.plugins.permissions._lock, lifetime():
                    self._commands._require_open()
                    self._check_stage(preview.plan, stamp, resolver)
                    for step, run in zip(preview.plan.steps, preview.runs):
                        self._runtime.plugins.bind(step.selection, run.inputs)
                    if preview not in self._pending:
                        raise ValueError("Preview discarded during acceptance.")
                    account = self._commands.store.revisions._memory
                    reservation = nullcontext()
                    if account is not None:
                        revisions = (item for key in preview.command_ids
                                     for item in staged.accepted_change(key).revisions)
                        runs = (staged.accepted_change(key).run for key in preview.command_ids)
                        reservation = account.stage(revisions, runs)
                    with reservation:
                        yield
                        # Only normal exit after acknowledgement makes receipts visible.
                        if preview.runs:
                            self._commands._adopt_migration(staged)
                        del self._pending[preview]
                        self._results[preview] = preview.result

            with context.activate():
                yield staged, publication
