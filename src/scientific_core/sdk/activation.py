"""Experimental host-controlled operations for trusted technology adapters."""
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from threading import Condition, Lock
from math import isfinite
from secrets import token_hex
from time import monotonic

from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed, _check_shutdown, _participating
from ..permissions import AccessAudit


@dataclass
class _Branch:
    factory: object
    dependencies: tuple
    state: str = "blocked"
    operations: dict = field(default_factory=dict)
    resources: ExitStack | None = None
    running: int = 0


@dataclass(frozen=True)
class _Grant:
    expiry: float | None
    generation: str = field(default_factory=lambda: token_hex(16))
    ticket: str = field(default_factory=lambda: token_hex(16))

    def valid(self):
        return self.expiry is None or monotonic() < self.expiry


@dataclass(frozen=True)
class _ScopedRead:
    """Bind continuations to a grant and recheck it at the read boundary."""
    callback: object

    def __call__(self, generation, resource, /, *args, **kwargs):
        return self.callback(generation, resource, *args, **kwargs)


@dataclass(frozen=True)
class _GuardedDownload:
    """Provide an operation with a short, revocation-serialized publication guard."""
    callback: object

    def __call__(self, guard, resource, /, *args, **kwargs):
        return self.callback(guard, resource, *args, **kwargs)


@dataclass(frozen=True)
class _CommitOperation:
    """Provide an admission ID and a guard for the short local commit."""
    callback: object

    def __call__(self, *args, **kwargs):
        return self.callback(*args, **kwargs)


@dataclass(frozen=True)
class ScopedClient:
    catalog: object
    call: object


@dataclass(frozen=True, slots=True)
class ComponentStatus:
    name: str
    state: str
    dependencies: tuple
    running: int
    grants: int


class ActivationManager:
    """Host authority for one application. Give participants only a scoped client."""

    def __init__(self, *, audit=None):
        self.decisions = AccessAudit() if audit is None else audit
        self._branches = {}
        self._grants = {}
        self._condition = Condition()
        self._lifecycle = Lock()
        self._audit = deque(maxlen=1024)
        self._closed = False

    def _require_open(self):
        if self._closed:
            raise ScopeClosed("Activation manager is closed.")

    def stop(self):
        """Revoke all grants before the host starts waiting for running work."""
        with self._condition:
            self._closed = True
            self._withdraw(lambda key: True)
            for branch in self._branches.values():
                branch.state = "blocked"

    def close(self):
        """Drain all admitted calls before releasing any branch dependencies."""
        _check_shutdown((id(self),))
        self.stop()
        with self._lifecycle:
            with self._condition:
                self._condition.wait_for(lambda: not any(b.running for b in self._branches.values()))
                resources = []
                # Dependencies must be registered before their dependents.
                for name, branch in reversed(self._branches.items()):
                    if branch.resources is not None:
                        resources.append(branch.resources)
                        self._audit.append(("closed", name))
                    branch.resources = None
                    branch.operations = {}
                    branch.factory = None
        errors = []
        for stack in resources:
            try:
                stack.close()
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup("Adapter shutdown failed", errors)

    def register(self, name, factory, *, dependencies=(), guarded_reads=()):
        """Register metadata only. Dependencies must already be registered."""
        _check_identifier(name, "Branch")
        deps = tuple(dependencies)
        guarded = tuple(guarded_reads)
        if len(set(guarded)) != len(guarded):
            raise ValueError("Duplicate guarded read.")
        for operation in guarded:
            _check_identifier(operation, "Operation")
        with self._condition:
            self._require_open()
            if name in self._branches or not callable(factory) or not set(deps) <= self._branches.keys():
                raise ValueError("Invalid branch, factory or dependency.")
            def start(scope):
                operations = dict(factory(scope))
                for op, callback in operations.items():
                    _check_identifier(op, "Operation")
                    if not callable(callback):
                        raise TypeError("Expected callable operation.")
                for op in guarded:
                    operations[op] = _ScopedRead(partial(_read_with_grant, operations[op]))
                return operations
            self._branches[name] = _Branch(start, deps)

    def state(self, name):
        with self._condition:
            return self._branches[name].state

    def allow(self, name):
        _check_shutdown((id(self),))
        with self._lifecycle, self._condition:
            self._require_open()
            branch = self._branches[name]
            if branch.state == "blocked":
                branch.state = "available"
                self._audit.append(("available", name))

    def activate(self, name):
        _check_shutdown((id(self),))
        with self._lifecycle:
            with self._condition:
                self._require_open()
                branch = self._branches[name]
                if branch.state == "active":
                    return
                if branch.state == "blocked" or any(self._branches[d].state != "active" for d in branch.dependencies):
                    raise PermissionError("Branch or dependency is unavailable.")
            with _participating(self), ExitStack() as stack:
                operations = branch.factory(stack)
                with self._condition:
                    self._require_open()
                    branch.operations = operations
                    branch.resources = stack.pop_all()
                    branch.state = "active"
                    self._audit.append(("active", name))

    def suspend(self, name, *, block=False):
        """Stop admissions, drain admitted calls, revoke grants and release resources."""
        _check_shutdown((id(self),))
        with self._lifecycle:
            with self._condition:
                self._require_open()
                branch = self._branches[name]
                if any(name in b.dependencies and b.state == "active" for b in self._branches.values()):
                    raise ValueError("Suspend dependent branches first.")
                if branch.state == "blocked" and not block:
                    return
                branch.state = "blocked" if block else "suspended"
                self._withdraw(lambda key: key[1] == name)
                self._condition.wait_for(lambda: branch.running == 0)
                resources, branch.resources = branch.resources, None
                branch.operations = {}
                self._audit.append((branch.state, name))
            if resources is not None:
                with _participating(self):
                    resources.close()

    def components(self):
        """Return dependency order and activity counts, without resource names."""
        with self._condition:
            return tuple(ComponentStatus(name, branch.state, branch.dependencies, branch.running,
                                         sum(key[1] == name and grant.valid()
                                             for key, grant in self._grants.items()))
                         for name, branch in self._branches.items())

    def activate_group(self, *names):
        """Prepare missing dependencies in registration order and expose the group together."""
        _check_shutdown((id(self),))
        with self._lifecycle:
            with self._condition:
                self._require_open()
                needed = set(names)
                for name, branch in reversed(self._branches.items()):
                    if name in needed:
                        needed.update(branch.dependencies)
                if not needed or not needed <= self._branches.keys():
                    raise ValueError("Expected registered components.")
                if any(self._branches[n].state == "blocked" for n in needed):
                    raise PermissionError("Blocked component or dependency.")
                new = {n: b for n, b in self._branches.items() if n in needed and b.state != "active"}
            with _participating(self), ExitStack() as cleanup:
                pending = {}
                for name, branch in new.items():
                    scope = ExitStack()
                    cleanup.callback(scope.close)
                    operations = branch.factory(scope)
                    pending[name] = operations, scope
                with self._condition:
                    self._require_open()
                    for name, branch in new.items():
                        branch.operations, branch.resources = pending[name]
                        branch.state = "active"
                        self._audit.append(("active", name))
                    cleanup.pop_all()
            return tuple(new)

    def suspend_group(self, *names, block=False):
        """Stop the named components and their dependents before draining any of them."""
        _check_shutdown((id(self),))
        with self._lifecycle:
            with self._condition:
                self._require_open()
                affected = set(names)
                if not affected or not affected <= self._branches.keys():
                    raise ValueError("Expected registered components.")
                for name, branch in self._branches.items():
                    if affected.intersection(branch.dependencies):
                        affected.add(name)
                order = [n for n in reversed(self._branches) if n in affected]
                for name in order:
                    branch = self._branches[name]
                    if branch.state != "blocked":
                        branch.state = "blocked" if block else "suspended"
                    self._audit.append((branch.state, name))
                self._withdraw(lambda key: key[1] in affected)
                self._condition.wait_for(lambda: not any(self._branches[n].running for n in order))
                cleanup = ExitStack()
                for name in reversed(order):
                    branch = self._branches[name]
                    if branch.resources is not None:
                        cleanup.callback(branch.resources.close)
                    branch.resources, branch.operations = None, {}
            with _participating(self):
                cleanup.close()
            return tuple(order)

    def _withdraw(self, predicate):
        keys = [key for key in self._grants if predicate(key)]
        for key in keys:
            self.decisions._record("scope.revoked", self._grants.pop(key).ticket)
        return len(keys)

    def revoke_actor(self, actor):
        """Withdraw every grant of one actor, including active scoped reads."""
        with self._condition:
            return self._withdraw(lambda key: key[0] == actor)

    def grant(self, actor, name, operation, resource, *, ttl=None):
        _check_identifier(actor, "Actor")
        if ttl is not None and (type(ttl) not in (int, float) or not isfinite(ttl) or ttl <= 0):
            raise ValueError("Expected a finite positive lifetime in seconds.")
        with self._condition:
            self._require_open()
            branch = self._branches[name]
            if branch.state != "active" or operation not in branch.operations:
                raise PermissionError("Operation unavailable.")
            key = actor, name, operation, resource
            if key in self._grants:
                self.decisions._record("scope.replaced", self._grants[key].ticket)
            grant = self._grants[key] = _Grant(None if ttl is None else monotonic() + ttl)
            self.decisions._record("scope.granted", grant.ticket)
            return grant.ticket

    def revoke(self, actor, name, operation, resource):
        with self._condition:
            grant = self._grants.pop((actor, name, operation, resource), None)
            if grant:
                self.decisions._record("scope.revoked", grant.ticket)

    def client(self, actor):
        _check_identifier(actor, "Actor")
        return ScopedClient(partial(self._catalog, actor), partial(self._call, actor))

    def _catalog(self, actor):
        with self._condition:
            return tuple(sorted({(n, op) for (a, n, op, _), grant in self._grants.items()
                                 if a == actor and grant.valid()}))

    @contextmanager
    def _guard(self, key, grant):
        with self._condition:
            if self._grants.get(key) is not grant or not grant.valid():
                self.decisions._record("scope.denied", grant.ticket)
                self._audit.append(("denied", *key[:3]))
                raise PermissionError("Permission changed during operation.")
            yield

    def _call(self, actor, name, operation, resource, /, *args, **kwargs):
        with _participating(self):
            return self._invoke(actor, name, operation, resource, *args, **kwargs)

    def _invoke(self, actor, name, operation, resource, /, *args, **kwargs):
        with self._condition:
            key = (actor, name, operation, resource)
            grant = self._grants.get(key)
            if grant is None or not grant.valid():
                self.decisions._record("scope.denied" if grant is None else "scope.expired",
                                       None if grant is None else grant.ticket)
                self._audit.append(("denied", actor, name, operation))
                raise PermissionError("Operation unavailable for this resource.")
            branch = self._branches[name]
            callback = branch.operations[operation]
            self._audit.append(("admitted", actor, name, operation))
            self.decisions._record("scope.admitted", grant.ticket)
            branch.running += 1
        try:
            if isinstance(callback, _CommitOperation):
                return callback(grant.ticket, partial(self._guard, key, grant), resource, *args, **kwargs)
            if isinstance(callback, _GuardedDownload):
                return callback(partial(self._guard, key, grant), resource, *args, **kwargs)
            if isinstance(callback, _ScopedRead):
                result = callback(grant.generation, resource, *args, **kwargs)
                with self._guard(key, grant):
                    return result
            return callback(resource, *args, **kwargs)
        finally:
            with self._condition:
                branch.running -= 1
                self._condition.notify_all()

    def audit(self):
        with self._condition:
            return tuple(self._audit)


def _read_with_grant(callback, generation, resource, /, *args, **kwargs):
    return callback(resource, *args, **kwargs)


def register_downloads(manager, sources, destination, staging, *, policy=None, budget=None,
                       branch="network-transport", chunk_size=1024 * 1024):
    """Expose only host-declared (URL, DataRef) pairs to scoped participants."""
    from ..transport.limits import TransferBudget

    if budget is not None and not isinstance(budget, TransferBudget):
        raise TypeError("Expected TransferBudget.")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("Expected a positive chunk size.")
    allowed_sources = dict(sources)

    def factory(scope):
        from ..transport.http_range import fetch

        def download(guard, resource):
            url, ref = allowed_sources[resource]
            return fetch(url, ref, destination, staging, policy=policy, budget=budget,
                         chunk_size=chunk_size, _guard=guard)

        return {"download": _GuardedDownload(download)}

    manager.register(branch, factory)


def register_chunk_reads(manager, store, manifests):
    """Expose verified blocks by host resource name; grants precede every RAM lookup."""
    resources = dict(manifests)

    def factory(scope):
        from ..transport.cache import CachePolicy

        def read(generation, resource, index, *, policy=CachePolicy.REUSE):
            return store.read_block(resources[resource], index, policy=policy)

        return {"read": _ScopedRead(read)}

    manager.register("chunk-storage", factory)


def register_metadata_queries(manager, indexes):
    """Expose complete, host-selected metadata indexes as separate resources."""
    from ..data import MetadataIndex

    resources = dict(indexes)
    for name, index in resources.items():
        _check_identifier(name, "Metadata resource")
        if type(index) is not MetadataIndex or index._manager is not manager:
            raise ValueError("Expected a metadata index from this application.")

    def page(generation, resource, query, /, *, cursor=None):
        return resources[resource]._page(query, cursor, generation)

    manager.register("metadata", lambda scope: {"page": _ScopedRead(page)})


def register_array_reads(manager, arrays):
    """Grant rectangular reads on host-selected arrays with fixed layouts and limits."""
    from ..data import ChunkedArray

    resources = dict(arrays)
    for name, array in resources.items():
        _check_identifier(name, "Array resource")
        if type(array) is not ChunkedArray:
            raise TypeError("Expected a ChunkedArray.")

    def read(generation, resource, region, /):
        return resources[resource].read(region)

    def read_many(generation, resource, regions, /):
        return resources[resource].read_many(regions)

    manager.register("arrays", lambda scope: {"read": _ScopedRead(read), "read_many": _ScopedRead(read_many)})
