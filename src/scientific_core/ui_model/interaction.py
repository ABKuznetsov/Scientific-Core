"""Transient, project-scoped navigation over exact revision references."""
from dataclasses import dataclass
from math import isfinite
from weakref import WeakSet

from ..data import MetadataPage, MetadataRow
from ..identity import ProjectRevision, RevisionRef
from ..identity.keys import _check_identifier
from .composition import CompositionPlan


class SelectionError(ValueError):
    """Stable reason for refusing a local selection or page delivery."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class SelectionState:
    revision: ProjectRevision
    sequence: int = 0
    refs: tuple[RevisionRef, ...] = ()
    focus: RevisionRef | None = None
    interval: tuple[int | float, int | float] | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PageRequest:
    """One local request. Identity also distinguishes a reopened view."""
    revision: ProjectRevision
    sequence: int


def _bound_views(app, plan, context):
    if plan is None:
        if context is not None:
            raise ValueError("A named state context requires a plan.")
        return None
    if type(plan) is not CompositionPlan:
        raise TypeError("Expected a validated composition.")
    if context is not None:
        _check_identifier(context, "State context")
        if not any(p.name == context and p.kind == "state" for p in app.composition.snapshot().contexts):
            raise SelectionError("unknown_context")
    live = app.composition.validate(plan.encode())
    if live != plan:
        raise SelectionError("stale_plan")
    return {node.instance_id: node for node in live.walk() if not node.degraded}


def _retained(previous, candidate):
    """Keep local contracts and parentage stable across moves between sibling positions."""
    parents = {child.instance_id: n.instance_id for n in previous.walk() for child in n.children}
    old = {n.instance_id: n for n in previous.walk()}
    kept = set()
    pending = [(candidate.root, None)]
    while pending:
        node, parent = pending.pop()
        before = old.get(node.instance_id)
        if (before is not None and parents.get(node.instance_id) == parent
                and before.descriptor == node.descriptor and before.implementation == node.implementation
                and before.properties == node.properties and before.bindings == node.bindings
                and before.lazy == node.lazy):
            kept.add(node.instance_id)
            pending.extend((child, node.instance_id) for child in node.children)
    return kept


def _interval(value):
    return (type(value) is tuple and len(value) == 2
            and all(type(n) is int or (type(n) is float and isfinite(n)) for n in value)
            and value[0] <= value[1])


class InteractionContext:
    """One selection shared by views of a single project in a live SDK session."""

    def __init__(self, app, project_id, *, plan=None, context=None, policy="clear"):
        if policy not in ("clear", "follow"):
            raise ValueError("Unknown selection revision policy.")
        self._app = app
        self._project = project_id
        self._policy = policy
        self._nodes = _bound_views(app, plan, context)
        self._plan = plan
        self._context_name = context
        self._instances = {}
        self._state = SelectionState(app.store.current(project_id).revision)
        self._views = {}
        self._by_id = None
        self.lifecycle = app.lifecycle.child()
        self.lifecycle.on_stop(self._release)

    def _release(self):
        self._by_id = None
        self._views.clear()
        self._instances.clear()
        self._nodes = self._plan = None
        self._app = None

    @property
    def plan(self):
        with self.lifecycle._guard():
            return self._plan

    def recompose(self, document, *, expected):
        """Validate a replacement before retiring changed instances. Pass the current plan by identity."""
        with self.lifecycle._guard():
            if self._plan is None or expected is not self._plan:
                raise SelectionError("stale_plan")
            registry = self._app.composition
        candidate = registry.validate(document)
        retained = _retained(expected, candidate)
        nodes = {node.instance_id: node for node in candidate.walk() if not node.degraded}

        def detach():
            if self._plan is not expected:
                raise SelectionError("stale_plan")
            retired = []
            for name in tuple(self._instances):
                if name not in retained:
                    retired.append(self._instances.pop(name))
                    self._views.pop(name, None)
            self._plan, self._nodes = candidate, nodes
            return retired

        self.lifecycle._retire(detach)
        return candidate

    def component(self, instance_id):
        """Lazily obtain the lifetime of a live logical component, including containers."""
        _check_identifier(instance_id, "Component instance")
        with self.lifecycle._guard():
            if self._nodes is None or instance_id not in self._nodes:
                raise SelectionError("unbound_view")
            return self._scope(instance_id)

    def _scope(self, instance_id):
        def detach():
            with self.lifecycle._lock:
                if self._instances.get(instance_id) is scope:
                    self._instances.pop(instance_id)

        scope = self._instances.get(instance_id)
        if scope is None:
            scope = self.lifecycle.child()
            scope.on_stop(detach)
            self._instances[instance_id] = scope
        return scope

    def _references(self):
        if self._by_id is None:
            refs = self._app.store.get(self._state.revision).refs
            self._by_id = {ref.object_id: ref for ref in refs}
        return self._by_id

    def _check_refs(self, refs):
        if any(type(ref) is not RevisionRef or self._references().get(ref.object_id) != ref for ref in refs):
            raise SelectionError("unknown_ref")

    def _sync(self):
        previous = self._state
        store = self._app.store
        state = store.current(self._project)
        if previous.revision != state.revision:
            # Reuse the same revision delta as the metadata index. In the usual
            # one-edit case no full project scan is needed to keep the selection.
            if self._by_id is not None:
                updates, removed = store._selection_delta(previous.revision, state)
                for key in removed:
                    self._by_id.pop(key, None)
                for ref in updates:
                    self._by_id[ref.object_id] = ref
            kept = {}
            if previous.refs:
                for ref in previous.refs:
                    new = self._by_id.get(ref.object_id)
                    if new == ref or (self._policy == "follow" and new is not None
                                      and store.revisions.get(new).snapshot.schema
                                      == store.revisions.get(ref).snapshot.schema):
                        kept[ref] = new
            refs = tuple(kept.values())
            focus = kept.get(previous.focus, refs[0] if refs else None)
            interval = previous.interval if focus == previous.focus else None
            self._state = SelectionState(state.revision, previous.sequence + 1, refs, focus, interval)
            for view in self._views.values():
                view._invalidate()
        return self._state

    @property
    def current(self):
        with self.lifecycle._guard():
            return self._sync()

    def _select(self, source, refs, revision, focus, interval):
        previous = self._sync()
        if type(revision) is not ProjectRevision or revision != previous.revision:
            raise SelectionError("stale_revision")
        if type(refs) is not tuple or any(type(r) is not RevisionRef for r in refs) or len(set(refs)) != len(refs):
            raise SelectionError("invalid_selection")
        if focus is None and refs:
            focus = refs[0]
        if ((focus is not None and (type(focus) is not RevisionRef or focus not in refs))
                or (interval is not None and (focus is None or not _interval(interval)))):
            raise SelectionError("invalid_selection")
        self._check_refs(refs)
        if (previous.refs, previous.focus, previous.interval) != (refs, focus, interval):
            self._state = SelectionState(revision, previous.sequence + 1, refs, focus, interval, source)
        return self._state

    def open_view(self, instance_id):
        """Create an independent pull reader with its own lifetime and page cursor."""
        _check_identifier(instance_id, "View instance")
        with self.lifecycle._guard():
            if self._nodes is not None:
                node = self._nodes.get(instance_id)
                if (node is None or self._context_name is None or not any(
                        b.kind == "state" and b.context == self._context_name for b in node.bindings)):
                    raise SelectionError("unbound_view")
            if instance_id in self._views:
                raise SelectionError("duplicate_view")
            view = SelectionView(self, instance_id)
            self._views[instance_id] = view
            return view

    def close(self):
        self.lifecycle.close()


class SelectionView:
    """A local selection participant. Only the host supplies pages and references."""

    def __init__(self, context, instance_id):
        self._context = context
        self._id = instance_id
        self._seen = -1
        self._subscriptions = WeakSet()
        self._invalidate()
        self.lifecycle = context._scope(instance_id)
        self.lifecycle.on_stop(self._detach)

    def _invalidate(self):
        self._request = None
        self._page = None

    def _detach(self):
        with self.lifecycle._lock:
            self._invalidate()
            for subscription in tuple(self._subscriptions):
                subscription.close()
            self._subscriptions.clear()
            if self._context._views.get(self._id) is self:
                self._context._views.pop(self._id)
            self._context = None

    @property
    def current(self):
        with self.lifecycle._guard():
            return self._context._sync()

    def poll(self):
        """Return the initial or latest changed state once. Intermediate changes coalesce."""
        with self.lifecycle._guard():
            state = self._context._sync()
            if state.sequence != self._seen:
                self._seen = state.sequence
                return state
            return None

    def subscribe(self, *, cursor=0):
        """Attach an independent project command subscription to this view."""
        with self.lifecycle._guard():
            subscription = self._context._app.commands.subscribe(self._context._project, cursor=cursor)
            self._subscriptions.add(subscription)
            return subscription

    def select(self, refs, *, revision, focus=None, interval=None):
        with self.lifecycle._guard():
            return self._context._select(self._id, refs, revision, focus, interval)

    def clear(self):
        with self.lifecycle._guard():
            return self._context._select(self._id, (), self.current.revision, None, None)

    def begin_page(self):
        """Invalidate the prior page and supersede any outstanding response."""
        with self.lifecycle._guard():
            state = self._context._sync()
            self._page = None
            self._request = PageRequest(state.revision, state.sequence)
            return self._request

    def accept_page(self, request, page):
        """Publish a complete page without changing selection or invoking callbacks."""
        with self.lifecycle._guard():
            state = self._context._sync()
            if request is None or request is not self._request or request.sequence != state.sequence:
                raise SelectionError("stale_request")
            if type(page) is not MetadataPage or page._origin != self._context._app._page_origin:
                raise SelectionError("foreign_page")
            if request.revision != page.revision:
                raise SelectionError("stale_page")
            if type(page.rows) is not tuple or any(type(row) is not MetadataRow for row in page.rows):
                raise SelectionError("invalid_row")
            self._context._check_refs(row.ref for row in page.rows)
            self._request = None
            self._page = page

    @property
    def page(self):
        with self.lifecycle._guard():
            self._context._sync()
            return self._page

    @property
    def selected_rows(self):
        """Indices on this view's current page only. Off-page selection is preserved."""
        with self.lifecycle._guard():
            state = self._context._sync()
            if self._page is None:
                return ()
            refs = set(state.refs)
            return tuple(i for i, row in enumerate(self._page.rows) if row.ref in refs)

    def select_row(self, page, index):
        with self.lifecycle._guard():
            if page is None or page is not self.page:
                raise SelectionError("stale_page")
            if type(index) is not int or not 0 <= index < len(page.rows):
                raise SelectionError("invalid_row")
            return self.select((page.rows[index].ref,), revision=page.revision)

    def close(self):
        self.lifecycle.close()
