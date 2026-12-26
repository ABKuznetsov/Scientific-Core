"""Opt-in reuse for deterministic adaptive calculations in a trusted SDK session."""
from concurrent.futures import Future, TimeoutError as WaitTimeout
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import re
from types import MappingProxyType

from ..commands.checkpoint import _canonical
from ..identity import SchemaRef
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..project import ProjectConflict
from ..resources import ResourceGroup
from ..revisions import ExternalSnapshot
from ..runtime import ValidationPolicy
from ..runtime.diagnostics import _counters
from ..runtime.reuse import _check_outputs, _has_output_proof, _input_layout
from ..transport import DataRef
from .incremental import Calculation, _check_source
from .plan_log import _encode
from .scientific import _resolve_inputs
from .state_store import StateStore


@dataclass(frozen=True, slots=True)
class ReusePolicy:
    """Host attestation. Exact reuse requires a deterministic, state-independent answer."""
    schema: SchemaRef | None = None
    exact: bool = True

    def __post_init__(self):
        if self.schema is not None and type(self.schema) is not SchemaRef:
            raise TypeError("Expected a versioned state schema.")
        if type(self.exact) is not bool or not (self.exact or self.schema):
            raise ValueError("Enable exact reuse or specify a state schema.")


@dataclass(frozen=True, slots=True)
class WorkflowCacheUsage:
    exact_hits: int
    computations: int
    warm_starts: int
    resumes: int
    memory_hits: int
    disk_hits: int
    durable_reads: int
    writes: int
    invalid: int
    bypasses: int
    pinned_bytes: int
    cached_bytes: int
    disk_bytes: int
    memory_evictions: int
    disk_evictions: int


@dataclass(frozen=True, slots=True)
class StateSource:
    command: str
    project_id: str
    scope: str
    policy: ReusePolicy
    calculation: Calculation
    pins: tuple
    key: str
    state_ref: DataRef | None = None
    outputs: tuple = ()
    seed: str | None = None

    @property
    def schema(self):
        return self.policy.schema

    @property
    def family(self):
        calc = self.calculation
        return (self.project_id, self.scope, self.schema, calc.selection, self.pins, calc.environment)


def _digest(items):
    return sha256(_canonical(_encode(items))).hexdigest()


def _describe(app, plan, step, command, scope, policy, *, live=False):
    calc = step.calculation
    project = plan.state.revision.project_id
    inputs = _resolve_inputs(calc, plan.state.outputs)
    snapshots = tuple(app.store.revisions.get(b.ref).snapshot for b in inputs)
    if live:
        # Scope separates exact hits, warm starts and retries. Replay checks
        # the recorded scope independently of today's catalogue. Separate even
        # untyped external inputs from legacy scopes with unknown layouts.
        if any(isinstance(s, ExternalSnapshot) for s in snapshots):
            scope += ("external-layout-v1", _input_layout(app, inputs))
        scope = _digest(scope)
    identities = tuple((b, value.schema, value.fingerprint) for b, value in zip(inputs, snapshots))
    pins = plan.pins[step.name]
    key = _digest((1, project, scope, policy.schema, calc.selection, pins, calc.environment, identities,
                   calc.parameters.schema, calc.parameters.fingerprint, calc.select_outputs))
    return StateSource(command, project, scope, policy, replace(calc, inputs=inputs), pins, key)


def _outputs(change):
    return _digest(tuple((b, r.snapshot.schema, r.snapshot.fingerprint)
                         for b, r in zip(change.run.outputs, change.revisions, strict=True)))


def prepare_cache(app, plan, event, change):
    """Pure checks used both before a durable transition and during private replay."""
    state = plan.state
    if state.terminal or state.request:
        raise ValueError("Inactive workflow.")
    if event.kind == "reuse":
        command, names, key = event.payload
        source = app._workflow_sources[command]
        if (type(names) is not tuple or not names or len(set(names)) != len(names)
                or not source.policy.exact or not source.outputs or source.key != key or change is not None):
            raise ValueError("Invalid cached result.")
        ready = {s.name: s for s in state._ready()}
        for name in names:
            step = ready[name]
            if _describe(app, plan, step, command, source.scope, source.policy).key != key:
                raise ValueError("Cached result has different dependencies.")
        if source.calculation.select_outputs:
            refs = set(app.store.get(state.revision).refs)
            if any(b.ref not in refs for b in source.outputs):
                raise ValueError("Reused output is not selected.")
        outputs = MappingProxyType({**state.outputs, **dict.fromkeys(names, source.outputs)})
        refs = tuple(b.ref for b in source.calculation.inputs)
        updated = replace(state, outputs=outputs, pending=tuple(s for s in state.pending if s.name not in names),
                          inputs=tuple(dict.fromkeys((*state.inputs, *refs))),
                          reused=state.reused + tuple((name, command) for name in names))
        return replace(plan, state=updated, generation=event.generation, cache_event=None,
                       pins={k: v for k, v in plan.pins.items() if k not in names})

    command, names, scope, schema, exact, key, seed, value = event.payload
    if (type(command) is not str or type(names) is not tuple or not names or len(set(names)) != len(names)
            or not re.fullmatch("[0-9a-f]{64}", scope)
            or any(dict(plan.outstanding).get(n) != command for n in names)):
        raise ValueError("Missing state attempt.")
    step = next(s for s in state.pending if s.name == names[0])
    source = _describe(app, plan, step, command, scope, ReusePolicy(schema, exact))
    prior = app._workflow_sources.get(command)
    if key != source.key or (prior and (prior.key != key or prior.policy != source.policy
                                       or prior.outputs or prior.seed != seed)):
        raise ValueError("Inconsistent state identity.")
    if seed is not None:
        origin = app._workflow_sources[seed]
        if (seed == command or origin.family != source.family or origin.state_ref is None
                or (not origin.outputs and (origin.key != key or
                    (not prior and dict(state.checkpoints).get(step.name) != seed)))):
            raise ValueError("Invalid starting state.")
        source = replace(source, seed=seed)
    if event.kind == "save_state":
        if (schema is None or type(value) is not DataRef or not 0 < value.size <= step.resources.memory_bytes
                or change is not None):
            raise ValueError("Invalid method checkpoint.")
        checkpoints = dict(state.checkpoints)
        checkpoints.update(dict.fromkeys(names, command))
        return replace(plan, generation=event.generation, cache_event=replace(source, state_ref=value),
                       state=replace(state, checkpoints=tuple(checkpoints.items())))
    result = plan.transition("accept_group", (command, names), change)
    if value != _outputs(change):
        raise ValueError("Output fingerprint mismatch.")
    source = replace(source, state_ref=prior.state_ref if prior else None, outputs=change.run.outputs)
    if seed:
        used = state.seeded + tuple((n, seed) for n in names)
        result = replace(result, state=replace(result.state, seeded=used))
    return replace(result, cache_event=source)


class StateChannel:
    """One outstanding worker-to-owner request. The worker never writes a journal."""
    def __init__(self, schema, initial):
        self.schema = schema
        self.initial = initial
        self.ready = Future()

    def save(self, ctx, snapshot):
        reply = Future()
        self.ready.set_result((snapshot, reply, ctx))
        while not reply.done():
            ctx.checkpoint()
            try:
                reply.result(timeout=.05)
            except WaitTimeout:
                continue
        reply.result()
        ctx.checkpoint()


class WorkflowCache:
    """Single writer. Indices contain receipts, never unverified payloads."""
    def __init__(self, app, project, group, scope, policy, authorize, compatible, directory,
                 memory_bytes, disk_bytes, trust_history):
        _check_identifier(scope, "Access scope")
        app.store.current(project)
        if type(group) is not ResourceGroup or group._scope._owners is not app.lifecycle._owners:
            raise ValueError("Expected this session's resource group.")
        if not callable(policy) or not callable(authorize) or (compatible is not None and not callable(compatible)):
            raise TypeError("Expected policy, authorization and optional state compatibility predicates.")
        if type(trust_history) is not bool:
            raise TypeError("Expected an explicit history trust policy.")
        self.app, self.project, self.group = app, project, group
        self.policy, self.authorize, self.compatible = policy, authorize, compatible
        self.scope = _digest((project, scope))
        self._trust = trust_history
        self._exact, self._latest, self._restored = {}, {}, {}
        self._hits = self._runs = self._warm = self._resumes = 0
        self._closed = False
        with group._scope._guard():
            self.store = StateStore(group, directory, memory_bytes, disk_bytes)
            group._scope.own(self)
        for source in app._workflow_sources.values():
            if source.project_id == project and (trust_history or source.command in app._workflow_handlers):
                self._index(source)

    def _index(self, source):
        if source.outputs:
            if not _has_output_proof(self.app.commands.accepted_change(source.command)):
                return
            if source.policy.exact:
                self._exact[source.key] = source
            if source.state_ref:
                self._latest[source.family] = source

    def _open(self):
        if self._closed or self.group._scope.closed:
            raise ScopeClosed("Workflow cache closed.")

    def _bind(self, app, project, group, journal):
        self._open()
        if (app, project, group) != (self.app, self.project, self.group):
            raise ValueError("Cache belongs to another project or resource group.")
        if self.store.root and (self.store.root.is_relative_to(journal._root)
                                or journal._root.is_relative_to(self.store.root)):
            raise ValueError("Use separate journal and state directories.")

    def usage(self):
        store = self.store
        memory = store.memory.usage()
        size = sum(p.stat().st_size for p in store._entries())
        return WorkflowCacheUsage(self._hits, self._runs, self._warm, self._resumes, store.ram,
                                  store.disk, store.durable, store.writes, store.invalid, store.bypasses,
                                  memory.pinned_bytes, memory.cached_bytes, size,
                                  memory.evictions, store.evictions)

    def clear(self):
        """Evict only disposable data. Published state and command receipts survive."""
        self._open()
        self.store.clear()

    def close(self):
        self._closed = True
        self.store.memory.close()
        self._exact.clear()
        self._latest.clear()
        self._restored.clear()

    def describe(self, flow, step, scope):
        self._open()
        policy = self.policy(step)
        if policy is None:
            return None
        if type(policy) is not ReusePolicy:
            raise TypeError("Expected a ReusePolicy or None.")
        if policy.schema and self.store.root is None:
            raise ValueError("State reuse requires durable storage.")
        return _describe(self.app, flow._plan, step, "", (self.scope, scope), policy, live=True)

    def _handler_matches(self, source, handler):
        previous = self.app._workflow_handlers.get(source.command, self._restored.get(source.command))
        return previous is handler or (previous is None and self._trust)

    def check(self, source, steps, handler):
        self._open()
        if not self._handler_matches(source, handler):
            raise ProjectConflict("State implementation changed.")
        calc = source.calculation
        for step in steps:
            if self.authorize(source, step) is not True:
                raise PermissionError("Workflow reuse denied.")
        _, current = self.app.plugins.bind(calc.selection, calc.inputs)
        if current is not handler:
            raise ProjectConflict("State implementation changed.")
        for binding in source.outputs:
            self.app.permissions.require(calc.selection.release, "read", binding.ref)
        if source.outputs:
            _check_outputs(self.app, self.app.commands.accepted_change(source.command))
        if source.command not in self.app._workflow_handlers:
            self._restored.setdefault(source.command, handler)

    def find(self, wanted, handler):
        if wanted.policy.exact:
            source = self._exact.get(wanted.key)
            if source is not None and self._handler_matches(source, handler):
                if wanted.calculation.select_outputs:
                    selected = set(self.app.store.current(self.project).refs)
                    if any(b.ref not in selected for b in source.outputs):
                        return None
                return source
        return None

    def has_candidate(self, wanted):
        return wanted is not None and wanted.policy.exact and wanted.key in self._exact

    def reuse(self, flow, steps, source, request, validate):
        with self.app.commands._write_guard():
            self.check(source, steps, request.handler)
            change = self.app.commands.accepted_change(source.command)
            _check_source(self.app, request, change.run)
            if request.expected != flow.state.revision:
                raise ProjectConflict("Workflow changed during reuse.")

        def publish(_):
            self.check(source, steps, request.handler)
            validate()
            _check_outputs(self.app, change)

        flow._transition("reuse", (source.command, tuple(s.name for s in steps), source.key), publish)
        self._hits += len(steps)
        if (metrics := _counters()) is not None:
            metrics.reused_steps += len(steps)
            metrics.cache_hits += 1

    @contextmanager
    def initial(self, wanted, steps, handler, retry):
        if not wanted.schema or self.compatible is None:
            yield None, None
            return
        if retry:
            source = self.app._workflow_sources.get(retry)
        else:
            source = self._latest.get(wanted.family)
        if (source is None or source.family != wanted.family or not source.state_ref
                or (retry and source.key != wanted.key) or not self._handler_matches(source, handler)):
            yield None, None
            return

        def check():
            self.check(source, steps, handler)

        check()
        if self.compatible(source, wanted.calculation) is not True:
            yield None, None
            return
        with self.store.acquire(source, check) as snapshot:
            if snapshot is not None:
                self.app.runtime._validate([("method state", snapshot)], ValidationPolicy.REQUIRED)
                check()
                self._resumes += int(bool(retry))
                self._warm += int(not retry)
            yield (source if snapshot is not None else None), snapshot

    def record(self, flow, call, steps, validate, *, change=None, snapshot=None):
        wanted = call.wanted
        command = call.request.run_id
        if snapshot is not None:
            with self.app.commands._write_guard():
                validate(None)
                if snapshot.schema != wanted.schema:
                    raise ValueError("Wrong method state schema.")
                self.app.runtime._validate([("method state", snapshot)], ValidationPolicy.REQUIRED)
                value = self.store.save(snapshot)
        else:
            value = _outputs(change)
        seed = call.seed.command if call.seed else None
        payload = (command, tuple(s.name for s in steps), wanted.scope, wanted.schema, wanted.policy.exact,
                   wanted.key, seed, value)
        flow._transition("save_state" if snapshot is not None else "store_result", payload, validate, change)
        self.app._workflow_handlers[command] = call.request.handler
        self._index(flow._plan.cache_event)
        if change is not None:
            self._runs += 1
        else:
            self.store.remember(flow._plan.cache_event, snapshot)
