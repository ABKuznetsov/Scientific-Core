"""Immutable project selections and single-writer transactions."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import chain
from threading import local

from ..identity import NamespaceId, StorageId, ObjectId, ProjectRevision, RevisionRef
from ..provenance import ProvenanceHistory, ProvenanceRecord
from ..revisions import ExternalSnapshot, ObjectRevision, RevisionHistory, Snapshot


_worker = local()


@contextmanager
def _prepare_only():
    """Forbid publication on this preparation thread, including nested callbacks."""
    previous = getattr(_worker, "preparing", False)
    _worker.preparing = True
    try:
        yield
    finally:
        _worker.preparing = previous


def _require_publication():
    if getattr(_worker, "preparing", False):
        raise RuntimeError("A background action cannot publish commands.")


def _inline_bytes(change, *, held=()):
    """Charge each distinct inline buffer once while the owner retains the edit."""
    sizes = {}

    def count(snapshot):
        if type(snapshot) is Snapshot and id(snapshot.payload) not in held:
            sizes[id(snapshot.payload)] = len(snapshot.payload)

    for revision in change.revisions:
        count(revision.snapshot)
    if change.run is not None:
        count(change.run.parameters)
        count(change.run.requested_parameters)
        count(change.run.prepared_parameters)
    return sum(sizes.values())


def _check_selection(refs):
    if type(refs) is not tuple or any(type(ref) is not RevisionRef for ref in refs):
        raise TypeError("Selections require a tuple of revision references.")
    if len({ref.object_id for ref in refs}) != len(refs):
        raise ValueError("A project selects at most one revision per object.")


_PAGE = 256


@dataclass(frozen=True, init=False)
class ProjectState:
    __slots__ = ("revision", "_pages")
    revision: ProjectRevision
    refs: tuple[RevisionRef, ...]

    def __init__(self, revision: ProjectRevision, refs: tuple[RevisionRef, ...] = ()):
        if type(revision) is not ProjectRevision:
            raise TypeError("A state requires a project revision.")
        _check_selection(refs)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "_pages", tuple(refs[i:i + _PAGE] for i in range(0, len(refs), _PAGE)))

    @property
    def refs(self):
        if len(self._pages) == 1:
            return self._pages[0]
        return tuple(chain.from_iterable(self._pages))

    def __reduce__(self):
        return ProjectState, (self.revision, self.refs)

    @classmethod
    def _shared(cls, revision, pages):
        # Internal only. The store already validated all replacements and additions.
        state = cls(revision)
        object.__setattr__(state, "_pages", pages)
        return state


@dataclass(frozen=True, slots=True)
class ProjectChange:
    expected: ProjectRevision
    select: tuple[RevisionRef, ...] = ()
    remove: tuple[ObjectId, ...] = ()
    revisions: tuple[ObjectRevision, ...] = ()
    run: ProvenanceRecord | None = None
    restore_from: ProjectRevision | None = None

    def __post_init__(self):
        if type(self.expected) is not ProjectRevision:
            raise TypeError("A change requires an expected project revision.")
        if self.restore_from is not None:
            if type(self.restore_from) is not ProjectRevision:
                raise TypeError("Expected a historical project revision.")
            if self.restore_from.project_id != self.expected.project_id or self.restore_from.number > self.expected.number:
                raise ValueError("Restore requires a state from the same project history.")
            if self.select or self.remove or self.revisions or self.run is not None:
                raise ValueError("A historical selection cannot be combined with other edits.")
        _check_selection(self.select)
        if type(self.remove) is not tuple or any(type(key) is not ObjectId for key in self.remove):
            raise TypeError("Removals require a tuple of object IDs.")
        removed = set(self.remove)
        if len(removed) != len(self.remove) or any(ref.object_id in removed for ref in self.select):
            raise ValueError("Conflicting operations on one object.")
        if type(self.revisions) is not tuple or any(type(r) is not ObjectRevision for r in self.revisions):
            raise TypeError("New revisions must be a tuple of ObjectRevision values.")
        if self.run is not None and type(self.run) is not ProvenanceRecord:
            raise TypeError("Expected a completed run.")


class ProjectConflict(ValueError):
    """The project has advanced beyond the caller's expected state."""


@dataclass(frozen=True, slots=True)
class RevisionChange:
    """A selected object changed its reference or its immutable record."""
    before: RevisionRef
    after: RevisionRef
    content_changed: bool
    schema_changed: bool
    parents_changed: bool
    storage_changed: bool

    @property
    def identity_conflict(self):
        """Two branches assigned different records to the same full reference."""
        return self.before == self.after


@dataclass(frozen=True, slots=True)
class ProjectDiff:
    """Selection changes in selection order. No payloads, resolver or write access."""
    before: ProjectRevision
    after: ProjectRevision
    added: tuple[RevisionRef, ...]
    removed: tuple[RevisionRef, ...]
    replaced: tuple[RevisionChange, ...]
    order_changed: bool


def _content_key(snapshot):
    size = snapshot.content.size if type(snapshot) is ExternalSnapshot else len(snapshot.payload)
    return snapshot.fingerprint, size


class ProjectStore:
    """One in-memory collection of projects sharing object and run histories."""

    def __init__(self, *, namespace=None, storage_id=None):
        if namespace is not None and type(namespace) is not NamespaceId:
            raise TypeError("Expected a NamespaceId.")
        if storage_id is not None and (namespace is None or type(storage_id) is not StorageId):
            raise TypeError("A storage ID requires a named store.")
        self._namespace = namespace
        self._storage_id = storage_id or (StorageId.new() if namespace else None)
        self._revisions = RevisionHistory(require_namespace=namespace is not None)
        self._provenance = ProvenanceHistory(self._revisions)
        self._states: dict[str, list[ProjectState]] = {}
        # Disposable fast path for readers following one edit at a time.
        self._last_edit = {}
        self._positions = {}

    @property
    def namespace(self):
        return self._namespace

    @property
    def storage_id(self):
        return self._storage_id

    def object_id(self, local_id):
        return ObjectId(local_id, self.namespace)

    @property
    def revisions(self):
        return self._revisions

    @property
    def provenance(self):
        return self._provenance

    def create(self, project_id: str) -> ProjectState:
        _require_publication()
        state = ProjectState(ProjectRevision(project_id, 0))
        if project_id in self._states:
            raise ValueError("Project ID already exists.")
        self._states[project_id] = [state]
        self._positions[project_id] = {}
        return state

    def current(self, project_id: str) -> ProjectState:
        return self._states[project_id][-1]

    def _index(self, current):
        key = current.revision.project_id
        if key not in self._positions:
            self._positions[key] = {r.object_id: i for i, r in enumerate(chain.from_iterable(current._pages))}
        return self._positions[key]

    def selected(self, project_id: str, object_id: ObjectId) -> RevisionRef:
        """Resolve a current selection without flattening the entire history page set."""
        current = self.current(project_id)
        i = self._index(current)[object_id]
        return current._pages[i // _PAGE][i % _PAGE]

    def get(self, revision: ProjectRevision) -> ProjectState:
        if type(revision) is not ProjectRevision:
            raise TypeError("Expected a project revision.")
        states = self._states[revision.project_id]
        if revision.number >= len(states):
            raise KeyError(revision)
        return states[revision.number]

    def states(self) -> tuple[ProjectState, ...]:
        return tuple(state for history in self._states.values() for state in history)

    def _migration_branch(self, project_id, objects):
        """Private branch for same-object revisions in one project. Share immutable data."""
        from copy import copy
        branch = copy(self)
        branch._states = {**self._states, project_id: self._states[project_id].copy()}
        branch._positions = self._positions.copy()
        if project_id in self._positions:
            branch._positions[project_id] = self._positions[project_id].copy()
        branch._last_edit = self._last_edit.copy()
        revisions = branch._revisions = copy(self.revisions)
        revisions._memory = None  # The private branch is charged only on acceptance.
        revisions._revisions = self.revisions._revisions.copy()
        revisions._ordinal = self.revisions._ordinal.copy()
        revisions._inline = self.revisions._inline.copy()
        revisions._parameters = self.revisions._parameters.copy()
        revisions._by_object = self.revisions._by_object.copy()
        for key in objects:
            revisions._by_object[key] = self.revisions._by_object[key].copy()
        runs = branch._provenance = copy(self.provenance)
        runs._revisions = revisions
        runs._runs = self.provenance._runs.copy()
        runs._producers = self.provenance._producers.copy()
        return branch

    def _adopt_migration(self, branch):
        # Preserve references held by services and readers of the single-writer store.
        branch.provenance._revisions = self.revisions
        branch.revisions._memory = self.revisions._memory
        self.revisions.__dict__ = branch.revisions.__dict__
        self.provenance.__dict__ = branch.provenance.__dict__
        self._states = branch._states
        self._positions = branch._positions
        self._last_edit = branch._last_edit

    def compare(self, before, after, *, other=None) -> ProjectDiff:
        """Compare two selections. Resolve after in other for a draft or reopened project."""
        target = self if other is None else other
        if not isinstance(target, ProjectStore):
            raise TypeError("Expected another project store.")
        left, right = self.get(before), target.get(after)
        if before.project_id != after.project_id:
            raise ValueError("Compare states of the same project.")
        return self._compare_states(left, right, target.revisions.get, shared_records=self is target)

    def _compare_states(self, left, right, resolve, *, shared_records):
        # A prepared edit in this store shares immutable records with its base.
        # Independent stores may disagree even when every ID matches.
        shared = {i for i, (a, b) in enumerate(zip(left._pages, right._pages))
                  if shared_records and a is b}
        old = {ref.object_id: (i * _PAGE + j, ref)
               for i, page in enumerate(left._pages) if i not in shared
               for j, ref in enumerate(page)}
        added, replaced = [], []
        reordered, last = False, -1
        for i, page in enumerate(right._pages):
            if i in shared:
                reordered |= last >= i * _PAGE
                last = i * _PAGE + len(page) - 1
                continue
            for ref in page:
                entry = old.pop(ref.object_id, None)
                if entry is None:
                    added.append(ref)
                    continue
                position, previous = entry
                reordered |= position < last
                last = position
                if shared_records and previous == ref:
                    continue
                a, b = self.revisions.get(previous), resolve(ref)
                change = RevisionChange(previous, ref,
                                        _content_key(a.snapshot) != _content_key(b.snapshot),
                                        a.snapshot.schema != b.snapshot.schema,
                                        a.parents != b.parents,
                                        type(a.snapshot) is not type(b.snapshot))
                if (previous != ref or change.content_changed or change.schema_changed
                        or change.parents_changed or change.storage_changed):
                    replaced.append(change)
        return ProjectDiff(left.revision, right.revision, tuple(added), tuple(ref for _, ref in old.values()),
                           tuple(replaced), reordered)

    def _preview_change(self, change):
        current, state, pending, _, _, _ = self._prepare_change(change)

        def resolve(ref):
            return pending[ref] if ref in pending else self.revisions.get(ref)

        return self._compare_states(current, state, resolve, shared_records=True)

    def _selection_delta(self, previous, state):
        """Changed selections and removals, including skipped edits and restores."""
        edit = self._last_edit.get(previous.project_id)
        if edit is not None and edit[0] == previous and edit[1] == state.revision:
            return edit[2], edit[3]
        old = {ref.object_id: ref for ref in self.get(previous).refs}
        changed = tuple(ref for ref in state.refs if old.pop(ref.object_id, None) != ref)
        return changed, tuple(old)

    def _restore_state(self, state: ProjectState, *, resolved=False) -> None:
        stamp = state.revision
        if stamp.number == 0:
            if state.refs:
                raise ValueError("Initial project state must be empty.")
            self.create(stamp.project_id)
            return
        current = self.current(stamp.project_id)
        if current.revision.number + 1 != stamp.number:
            raise ValueError("Project history must be contiguous.")
        if not resolved:
            for ref in state.refs:
                self.revisions.get(ref)
        old = current._pages
        if len(old) > 1 or len(state._pages) > 1:
            pages = tuple(old[i] if i < len(old) and old[i] == page else page
                          for i, page in enumerate(state._pages))
            state = ProjectState._shared(stamp, pages)
        elif old and old == state._pages:
            state = ProjectState._shared(stamp, old)
        self._states[stamp.project_id].append(state)
        self._positions.pop(stamp.project_id, None)

    def _edit(self, current, change, resolve):
        if change.restore_from is not None:
            return self.get(change.restore_from)._pages, (), None
        if change.remove:
            selection = {ref.object_id: ref for ref in current.refs}
            for obj in change.remove:
                del selection[obj]
            changed = tuple(ref for ref in change.select if selection.get(ref.object_id) != ref)
            for ref in changed:
                resolve(ref)
                selection[ref.object_id] = ref
            refs = tuple(selection.values())
            return tuple(refs[i:i + _PAGE] for i in range(0, len(refs), _PAGE)), changed, None
        if not change.select:
            return current._pages, (), {}
        positions = self._index(current)
        pages = list(current._pages)
        pending, added, changed = {}, {}, []
        for ref in change.select:
            index = positions.get(ref.object_id)
            if index is None:
                index = len(positions) + len(added)
                added[ref.object_id] = index
            page, pos = divmod(index, _PAGE)
            if page < len(pages) and pos < len(pages[page]) and pages[page][pos] == ref:
                continue
            resolve(ref)
            changed.append(ref)
            if page == len(pages):
                pages.append(())
            if page not in pending:
                pending[page] = list(pages[page])
            pending[page][pos:pos+1] = (ref,)
        for page, items in pending.items():
            pages[page] = tuple(items)
        return tuple(pages), tuple(changed), added

    def apply(self, change: ProjectChange) -> ProjectState:
        return self._apply(change)

    def _prepare_change(self, change):
        if type(change) is not ProjectChange:
            raise TypeError("Expected a ProjectChange.")
        current = self.current(change.expected.project_id)
        if current.revision != change.expected:
            raise ProjectConflict(f"Expected {change.expected}, current revision is {current.revision}.")
        pending = self.revisions._prepare(change.revisions)

        def resolve(ref):
            if ref in pending:
                return pending[ref]
            return self.revisions.get(ref)

        producers = None
        if change.run is not None:
            ordinals = self.revisions._ordinal
            pending_ordinals = {ref: i for i, ref in enumerate(pending, start=len(ordinals))}

            def ordinal(ref):
                return pending_ordinals[ref] if ref in pending_ordinals else ordinals[ref]

            producers = self.provenance._prepare(change.run, resolve, ordinal)
        pages, changed, added = self._edit(current, change, resolve)
        state = ProjectState._shared(current.revision.next(), pages)
        return current, state, pending, producers, changed, added

    def _apply(self, change, before_publish=None, *, credit=None, action_parameter=None):
        _require_publication()
        current, state, pending, producers, changed, added = self._prepare_change(change)
        # All domain validation finishes before publishing to the three histories.
        account = self.revisions._memory
        run = change.run
        if run is not None or action_parameter is not None:
            shared = {item.snapshot.fingerprint: item.snapshot for item in pending.values()
                      if type(item.snapshot) is Snapshot}
            if run is not None:
                run = self.provenance._shared(run, shared)
            action_parameter = self.revisions._parameter(action_parameter, shared)
        runs = () if run is None else (run,)
        parameters = (action_parameter,) if action_parameter is not None else ()
        reservation = (account.stage(pending.values(), runs, credit, parameters=parameters)
                       if account is not None else nullcontext())
        with reservation:
            if before_publish is not None:
                before_publish()
            self.revisions._commit(pending)
            if run is not None:
                self.provenance._commit(run, producers)
            if action_parameter is not None:
                self.revisions._parameters.setdefault(action_parameter.fingerprint, action_parameter)
            self._states[state.revision.project_id].append(state)
        if added is None:
            self._positions.pop(state.revision.project_id, None)
        elif added:
            self._positions[state.revision.project_id].update(added)
        if change.restore_from is None:
            self._last_edit[state.revision.project_id] = (
                current.revision, state.revision, changed, change.remove)
        else:
            self._last_edit.pop(state.revision.project_id, None)
        return state
