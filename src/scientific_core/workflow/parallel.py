"""Bounded direct calls. Only the owner touches the project and its journal."""
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from contextvars import Context
from dataclasses import dataclass, field, replace
from threading import Event

from ..persistence.journal import JournalCommitUnknown
from ..project import ProjectConflict
from ..resources import ResourceBusy
from ..resources.execution import Admission
from ..runtime import Invocation, ValidationPolicy
from ..runtime.context import ExecutionContext
from ..runtime.diagnostics import _counters, _queued_trace, _worker_trace
from ..runtime.reuse import _finish_reusable
from ..transport.memory import _task_memory
from .plan import PlanStep, _work_key
from .reuse import StateChannel, StateSource
from .scientific import _resolve_inputs


@dataclass
class _Call:
    steps: tuple[PlanStep, ...]
    scope: str | None
    grant: Admission | None
    request: Invocation
    stop: Event = field(default_factory=Event)
    withdrawn: set = field(default_factory=set)
    wanted: StateSource | None = None
    seed: StateSource | None = None
    channel: StateChannel | None = None
    leases: ExitStack = field(default_factory=ExitStack)

    def release(self, status):
        try:
            if self.channel is not None:
                self.channel.initial = None
            self.leases.close()
        finally:
            self.grant.release(status)

    def invoke(self, trace):
        def work(ctx):
            if self.channel is None:
                return ctx, self.request.execute()
            method = ExecutionContext(parent=ctx, progress=ctx.report)
            method._state_channel = self.channel
            return ctx, self.request._execute(method)

        with _worker_trace(trace):
            return self.grant.group._calls.invoke(
                self.grant, work, self.steps[0].time_ms / 1000, self.stop.is_set)


class _Dispatch:
    def __init__(self, flow, cancelled, cancel_step, share_scope, retry):
        self.flow = flow
        self.group = flow._resources
        self.app = flow._app
        self.cancelled = cancelled
        self.cancel_step = cancel_step
        self.share_scope = share_scope
        self.retry = retry
        self.cache = flow._cache
        self.active = {}
        self.skipped = set()
        self._hints = {}

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise CancelledError("Workflow cancelled.")
        self.flow._check()

    def poll(self, call):
        if self.cancel_step is not None:
            for step in call.steps:
                if step.name not in call.withdrawn and self.cancel_step(step.name):
                    call.withdrawn.add(step.name)
            if len(call.withdrawn) == len(call.steps):
                call.stop.set()

    def scope(self, step):
        value = self.share_scope(step) if self.share_scope is not None else None
        if value is not None and (type(value) is not str or not value):
            raise ValueError("Expected a nonempty access scope or None.")
        return value

    def groups(self, remaining, free):
        if self.retry is not None:
            return [(None, (self.retry,))]
        state = self.flow.state
        ready = sorted(state._ready(), key=lambda s: -s.priority)
        if self.share_scope is None and self.cache is None:
            remaining = free if remaining is None else min(remaining, free)
        groups = {}
        count = 0
        with self.app.commands._write_guard():
            for step in ready:
                if step.name in self.skipped:
                    continue
                if self.cancel_step is not None and self.cancel_step(step.name):
                    self.skipped.add(step.name)
                    continue
                scope = self.scope(step)
                policy = self.cache.policy(step) if scope is not None and self.cache else None
                key = (scope, step.name if scope is None else (_work_key(step, state.outputs), policy))
                groups.setdefault(key, []).append(step)
                count += 1
                if count == remaining:
                    break
            if self.cache is not None:
                # Break priority ties in favour of verified receipt candidates. Lookups
                # need no worker grant. The full live checks still run at launch.
                def order(item):
                    (scope, _), steps = item
                    step = steps[0]
                    # The pending graph cannot be edited during a drain. Hash pinned
                    # bindings once for ordering, then independently verify at dispatch.
                    key = (step.name, scope)
                    if key not in self._hints:
                        self._hints[key] = self.cache.describe(self.flow, step, scope)
                    wanted = self._hints[key]
                    return -step.priority, not self.cache.has_candidate(wanted)
                groups = dict(sorted(groups.items(), key=order))
        return [(scope, tuple(steps)) for (scope, _), steps in groups.items()]

    def validate(self, call, steps, *, publishing=False):
        self.check()
        for step in steps:
            self.flow._allow(self.flow._plan, step)
            if self.scope(step) != call.scope:
                raise PermissionError("Workflow access scope changed.")
            if self.cache is not None:
                current = self.cache.describe(self.flow, step, call.scope)
                if ((current is None) != (call.wanted is None) or
                        current and (current.key != call.wanted.key or current.policy != call.wanted.policy)):
                    raise ProjectConflict("Workflow reuse policy changed.")
            calc = step.calculation
            inputs = _resolve_inputs(calc, self.flow.state.outputs)
            _, handler = self.app.plugins.bind(calc.selection, inputs)
            if inputs != call.request.data.inputs or handler is not call.request.handler:
                raise ProjectConflict("Workflow inputs or implementation changed.")
        if call.seed:
            self.cache.check(call.seed, steps, call.request.handler)
        if publishing and self.cancel_step is not None:
            self.poll(call)
            if any(step.name in call.withdrawn for step in steps):
                raise CancelledError("Consumer withdrew during publication.")
        self.check()

    def checkpoint(self, call):
        channel = call.channel
        snapshot, reply, ctx = channel.ready.result()
        channel.ready = Future()
        try:
            self.poll(call)
            steps = tuple(s for s in call.steps if s.name not in call.withdrawn)

            def validate(_):
                ctx.checkpoint()
                self.validate(call, steps, publishing=True)
                ctx.checkpoint()

            self.cache.record(self.flow, call, steps, validate, snapshot=snapshot)
        except JournalCommitUnknown as exc:
            reply.set_exception(exc)
            raise
        except Exception as exc:
            reply.set_exception(exc)
        else:
            reply.set_result(None)

    def launch(self, pool, scope, steps):
        flow = self.flow
        first = steps[0]
        calc = first.calculation
        inputs = _resolve_inputs(calc, flow.state.outputs)
        wanted = source = None
        if self.cache is not None:
            with self.app.commands._write_guard():
                for step in steps:
                    flow._allow(flow._plan, step)
                wanted = self.cache.describe(flow, first, scope)
                if wanted and self.retry is None:
                    _, handler = self.app.plugins.bind(calc.selection, inputs)
                    source = self.cache.find(wanted, handler)
                    if source:
                        request = self.app.runtime.capture(flow._project, first.name, calc.selection, inputs,
                                                           calc.parameters, validation=ValidationPolicy.REQUIRED)
            if source:
                call = _Call(steps, scope, None, request, wanted=wanted)
                def validate_reuse():
                    self.validate(call, steps, publishing=True)
                self.cache.reuse(flow, steps, source, request, validate_reuse)
                return
        grant = Admission(self.group, first.resources, "batch", None)
        if not grant.acquire(first.resources.slots):
            return grant.reason
        call = None
        try:
            with (self.app.commands._write_guard(),
                  _task_memory(self.group._host.memory, first.resources.memory_bytes)):
                for step in steps:
                    flow._allow(flow._plan, step)
                request = self.app.runtime.capture(
                    flow._project, first.name, calc.selection, inputs,
                    calc.parameters, validation=ValidationPolicy.REQUIRED)
                call = _Call(steps, scope, grant, request, wanted=wanted)
                if wanted and wanted.schema:
                    retry = dict(flow.state.checkpoints).get(first.name) if self.retry is not None else None
                    call.seed, initial = call.leases.enter_context(
                        self.cache.initial(wanted, steps, request.handler, retry))
                    call.channel = StateChannel(wanted.schema, initial)
            def start(_):
                self.validate(call, steps, publishing=True)

            if self.retry is not None:
                flow._transition("retry", first.name, start)
            else:
                flow._transition("fork", tuple(s.name for s in steps), start)
            call.request = replace(request, run_id=flow._plan.command)
            future = Context().run(pool.submit, Context().run, call.invoke, _queued_trace())
            self.active[future] = call
        except BaseException:
            if call is None:
                grant.release("dispatch_failed")
            else:
                call.release("dispatch_failed")
            raise

    def finish(self, call, future):
        flow = self.flow
        ctx, result = future.result()
        self.poll(call)
        ctx.checkpoint()
        steps = tuple(s for s in call.steps if s.name not in call.withdrawn)
        with (self.app.commands._write_guard(),
              _task_memory(self.group._host.memory, call.grant.granted.memory_bytes)):
            self.validate(call, steps)
            change = _finish_reusable(self.app, result) if call.wanted else self.app.runtime.finish(result)
            if steps[0].calculation.select_outputs:
                change = replace(change, select=tuple(b.ref for b in change.run.outputs))
            # Only sibling acceptances can advance this live plan. The bindings are
            # immutable but concurrent selections of the same object must conflict.
            if change.expected != flow.state.revision:
                if change.select:
                    store = self.app.store
                    changed, removed = store._selection_delta(change.expected, store.current(flow._project))
                    touched = {r.object_id for r in changed}.union(removed)
                    if any(r.object_id in touched for r in change.select):
                        raise ProjectConflict("Concurrent steps selected the same object.")
                change = replace(change, expected=flow.state.revision)

        def before_commit(_):
            self.validate(call, steps, publishing=True)
            ctx.checkpoint()

        # A recipient list cannot be edited once serialized. A withdrawal
        # during staging aborts this receipt without publishing a partial list.
        self.poll(call)
        ctx.checkpoint()
        steps = tuple(s for s in steps if s.name not in call.withdrawn)
        command = call.request.run_id
        if call.wanted:
            self.cache.record(flow, call, steps, before_commit, change=change)
        elif call.withdrawn:
            flow._transition("accept_group", (command, tuple(s.name for s in steps)), before_commit, change)
        else:
            flow._transition("accept", command, before_commit, change)
        if (metrics := _counters()) is not None:
            metrics.executed_steps += 1
            metrics.reused_steps += len(steps) - 1
        if call.withdrawn:
            raise CancelledError("A shared consumer was cancelled.")

    def run(self, pool, width, limit):
        started = 0
        error = None
        while True:
            self.check()
            if error is None and len(self.active) < width and (limit is None or started < limit):
                remaining = None if limit is None else limit - started
                for scope, steps in self.groups(remaining, width - len(self.active)):
                    try:
                        reason = self.launch(pool, scope, steps)
                    except JournalCommitUnknown:
                        raise
                    except Exception as exc:
                        error = exc
                        break
                    if reason is not None:
                        if not self.active:
                            raise ResourceBusy(reason)
                        break
                    started += len(steps)
                    if len(self.active) == width:
                        break
            if not self.active:
                if error is not None:
                    raise error
                if self.cache and self.retry is None and (limit is None or started < limit) and any(
                        s.name not in self.skipped for s in self.flow.state._ready()):
                    continue
                if self.skipped:
                    raise CancelledError("Step cancelled before admission.")
                return started
            for call in self.active.values():
                self.poll(call)
            timeout = .02 if self.cancelled is not None or self.cancel_step is not None else None
            machine = self.group.machine
            if machine is not None and timeout is None:
                # The next worker can become admissible before a running sibling
                # exits. Revisit the shared ceiling even without cancellation hooks.
                timeout = max(.1, min(1., machine._interval))
            signals = {c.channel.ready: c for c in self.active.values() if c.channel}
            done, _ = wait((*self.active, *signals), timeout=timeout, return_when=FIRST_COMPLETED)
            if machine is not None and not done:
                machine._poll_active()
            for signal, call in signals.items():
                if signal in done:
                    self.checkpoint(call)
            for future in tuple(self.active):
                if future not in done:
                    continue
                call = self.active.pop(future)
                try:
                    self.finish(call, future)
                except JournalCommitUnknown:
                    raise
                except Exception as exc:
                    # Do not admit additional work after failure. Collect every
                    # already running sibling, preserving its independent receipt.
                    if error is None:
                        error = exc
                finally:
                    call.release("exited")


def drain(flow, workers, limit, cancelled, cancel_step, share_scope, retry=None):
    dispatch = _Dispatch(flow, cancelled, cancel_step, share_scope, retry)
    width = min(workers, dispatch.group.limits.slots, len(flow.state.pending))
    with dispatch.group._calls.tracked(), dispatch.app.commands._owner_only():
        try:
            with ThreadPoolExecutor(max_workers=width) as pool:
                try:
                    return dispatch.run(pool, width, limit)
                finally:
                    for call in dispatch.active.values():
                        call.stop.set()
        finally:
            # Even a shutdown or a failed host callback must join before release.
            for call in dispatch.active.values():
                call.release("stopped")
