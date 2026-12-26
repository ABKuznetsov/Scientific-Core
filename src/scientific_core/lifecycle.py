"""Explicit ownership, cooperative cancellation and ordered release."""
from contextlib import ExitStack, contextmanager
from threading import RLock, local
from weakref import ref


_calls = local()


@contextmanager
def _participating(owner):
    """Track nested calls on the executing thread, including branch adapters."""
    previous = getattr(_calls, "active", ())
    _calls.active = previous + (id(owner),)
    try:
        yield
    finally:
        _calls.active = previous


def _check_shutdown(owners):
    if any(key in owners for key in getattr(_calls, "active", ())):
        raise RuntimeError("A participant cannot wait for its own session to close.")


class ScopeClosed(RuntimeError):
    """The host has stopped admissions for this lifetime."""


class _ScopedView:
    """Session-owned views can also be closed individually by the reader."""
    _scope_registration = None

    def _release_owner(self):
        registration = self._scope_registration
        if registration is None:
            return
        owner, close = registration[0](), registration[1]()
        if owner is None:
            return
        with owner._lock:
            # Shutdown has already taken over the callback stack.
            if owner._closed or owner._owned.get(id(self)) is not self:
                return
            for i in range(len(owner._release) - 1, -1, -1):
                if owner._release[i] is close:
                    del owner._release[i]
                    del owner._owned[id(self)]
                    owner._owners.remove(id(self))
                    self._scope_registration = None
                    return


class ResourceScope:
    """Single-owner tree. Stop the whole subtree before waiting for any worker."""

    def __init__(self):
        self._lock = RLock()
        self._shutdown = RLock()
        self._owners = set()
        self._parent = None
        self._children = {}
        self._closed = False
        self._finished = False
        self._cleanup_errors = 0
        self._owned = {}
        self._stop = []
        self._tasks = []
        self._drain = []
        self._release = []

    @property
    def closed(self):
        with self._lock:
            return self._closed

    def status(self):
        """Report this scope's shutdown phase, direct ownership and cleanup errors."""
        with self._lock:
            phase = "closed" if self._finished else "closing" if self._closed else "open"
            return {"phase": phase, "owned": len(self._owned), "children": len(self._children),
                    "cleanup_errors": self._cleanup_errors}

    @contextmanager
    def _snapshot_guard(self, expected_closed):
        # A fresh export after a successful drain is used by package updates.
        # A write which started in an earlier phase must not cross shutdown.
        with self._lock:
            if self._closed != expected_closed or self._closed and (not self._finished or self._cleanup_errors):
                raise ScopeClosed("Session changed or did not finish cleanup.")
            yield

    @contextmanager
    def _guard(self):
        # Serialize short state publications with the shutdown boundary.
        with self._lock:
            if self._closed:
                raise ScopeClosed("Resource scope is closed.")
            yield

    def child(self):
        with self._guard():
            child = ResourceScope()
            child._parent = self
            child._lock = self._lock
            child._shutdown = self._shutdown
            child._owners = self._owners
            self._children[child] = None
            return child

    def _register(self, phase, callback):
        if not callable(callback):
            raise TypeError("Expected a callable.")
        with self._guard():
            phase.append(callback)

    def on_stop(self, callback):
        """End subscriptions or signal cancellation. Callbacks must not wait."""
        self._register(self._stop, callback)

    def on_drain(self, callback):
        """Join remaining adapter calls after local tasks exit."""
        self._register(self._drain, callback)

    def defer(self, callback):
        """Run this release callback after workers exit, in reverse registration order."""
        self._register(self._release, callback)

    def own(self, resource, *, drain=False):
        """Take responsibility for a closeable resource within this tree."""
        from .tasks import LatestPreview, TaskManager

        close = getattr(resource, "close", None)
        if not callable(close) or isinstance(resource, ResourceScope):
            raise TypeError("Expected a resource with close(). Use child() for scopes.")
        with self._guard():
            key = id(resource)
            if key in self._owners:
                raise ValueError("Resource already owned by a scope.")
            self._owners.add(key)
            self._owned[key] = resource
            if isinstance(resource, (TaskManager, LatestPreview)):
                self._tasks.append(resource)
            elif drain:
                self._drain.append(close)
            else:
                self._release.append(close)
                if isinstance(resource, _ScopedView):
                    resource._scope_registration = ref(self), ref(close)
            return resource

    def enter(self, manager):
        """Enter a host-provided context manager until this scope releases resources."""
        with self._guard():
            with ExitStack() as stack:
                value = stack.enter_context(manager)
                if self._closed:
                    raise ScopeClosed("Closed while entering a resource.")
                self._release.append(stack.pop_all().close)
                return value

    def __enter__(self):
        with self._guard():
            return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Reject new work, signal cancellation, drain and release exactly once."""
        self._retire()

    def _retire(self, detach=None):
        """Detach selected direct children at the same boundary as a plan change."""
        _check_shutdown(self._owners)
        with self._shutdown:
            with self._lock:
                if self._closed:
                    if detach is not None:
                        raise ScopeClosed("Resource scope is closed.")
                    return
                scopes = [self] if detach is None else detach()
                for root in scopes:
                    if root._parent is not None:
                        root._parent._children.pop(root)
                for scope in scopes:
                    scope._closed = True
                    scopes.extend(scope._children)
                    scope._children.clear()
                    scope._parent = None

            errors = []

            def attempt(scope, callback):
                try:
                    callback()
                except BaseException as error:
                    errors.append(error)
                    with scope._lock:
                        scope._cleanup_errors += 1

            # No state lock while user callbacks or worker joins run. In particular,
            # a late worker must be able to observe ScopeClosed and exit.
            for scope in scopes:
                for callback in scope._stop:
                    attempt(scope, callback)
                scope._stop.clear()
                for tasks in scope._tasks:
                    attempt(scope, tasks.stop)
            for scope in reversed(scopes):
                for tasks in reversed(scope._tasks):
                    attempt(scope, tasks.close)
                scope._tasks.clear()
            for phase in ("_drain", "_release"):
                for scope in reversed(scopes):
                    callbacks = getattr(scope, phase)
                    while callbacks:
                        attempt(scope, callbacks.pop())
            with self._lock:
                for scope in scopes:
                    self._owners.difference_update(scope._owned)
                    scope._owned.clear()
                    scope._finished = True
                if detach is None:
                    self._cleanup_errors = len(errors)
            if errors:
                raise BaseExceptionGroup("Resource shutdown failed", errors)
