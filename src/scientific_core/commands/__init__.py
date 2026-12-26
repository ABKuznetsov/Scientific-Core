"""Apply project commands exactly once within a single-writer session."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from threading import RLock, get_ident
from weakref import WeakSet

from ..events import (BookmarkError, CursorConflict, EventCursor, EventSubscription, HistoryEntry,
                      HistoryPage, ProjectChanged, _bookmark, _read_bookmark)
from ..identity import ProjectRevision
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..project import ProjectChange, ProjectConflict, ProjectState, ProjectStore, _require_publication
from ..revisions import ObjectRevision, Snapshot


@lru_cache(maxsize=96)
def _shape(cls):
    return cls.__name__.encode("ascii") + b"(", tuple(f.name for f in fields(cls) if f.init)


def _feed(digest, value):
    """Version 1 receipt fingerprint. Never serialize or resolve a snapshot payload."""
    if value is None:
        digest.update(b"null;")
    elif type(value) is str:
        digest.update(json.encoder.encode_basestring_ascii(value).encode("ascii") + b";")
    elif type(value) is int:
        digest.update(str(value).encode("ascii") + b";")
    elif type(value) is Snapshot:
        digest.update(b"Snapshot(")
        _feed(digest, value.schema)
        _feed(digest, value.fingerprint)
        digest.update(b")")
    elif type(value) is tuple:
        digest.update(b"[")
        for item in value:
            _feed(digest, item)
        digest.update(b"]")
    elif is_dataclass(value):
        tag, names = _shape(type(value))
        digest.update(tag)
        for name in names:
            _feed(digest, getattr(value, name))
        digest.update(b")")
    else:
        digest.update(json.dumps(value, ensure_ascii=True).encode("ascii") + b";")


def _event_digest(store, previous, event, request, state):
    digest = sha256(previous)
    _feed(digest, event)
    _feed(digest, request)
    # Action receipts contain parameters only. Include the observed selection
    # changes, even when two forks reused the same output revision ID.
    before = store.get(event.before)
    if request[0] == "apply":
        for ref in request[1].select:
            _feed(digest, store.revisions.get(ref))
    else:
        _feed(digest, sum(map(len, state._pages)))
        position = 0
        for i, page in enumerate(state._pages):
            old = before._pages[i] if i < len(before._pages) else ()
            if page is not old:
                for j, ref in enumerate(page):
                    if j >= len(old) or old[j] != ref:
                        _feed(digest, position + j)
                        _feed(digest, store.revisions.get(ref))
            position += len(page)
    return digest.digest()


@dataclass
class _History:
    head: ProjectRevision
    undo: list[ProjectRevision] = field(default_factory=list)
    redo: list[ProjectRevision] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _SingleEdit:
    """Lossless form of an apply with one new, selected revision and no other edits."""
    before: ProjectRevision
    state: ProjectState
    item: ObjectRevision

    def expand(self):
        change = ProjectChange(self.before, (self.item.ref,), revisions=(self.item,))
        return ("apply", change), self.state


# Prefix checkpoints preserve the SC1 digest while bounding random resume work.
_CURSOR_STEP = 256


class CommandSession:
    def __init__(self, store: ProjectStore, *, before_apply=None, commit_guard=None):
        self.store = store
        self._before_apply = before_apply
        self._commit_guard = commit_guard
        self._accepted = {}
        self._single_edits = 0
        # Action receipts contain parameters only. Keep the actual edit for delta writers.
        self._action_changes = {}
        self._action_runs = {}
        self._events = []
        self._prefixes = []
        self._cursor_lock = RLock()
        self._recent_cursor = None
        self._histories = {}
        self._navigation_sources = {}
        self._closed = False
        self._writing = False
        self._writer = None
        self._subscriptions = WeakSet()

    def close(self):
        """End live subscriptions and writes. History remains readable."""
        self._closed = True
        # Bound methods otherwise keep the entire application and its store
        # alive until cyclic collection, long after releasing the host charge.
        self._before_apply = self._commit_guard = None
        for subscription in tuple(self._subscriptions):
            subscription.close()
        self._subscriptions.clear()

    def _require_open(self):
        if self._closed:
            raise ScopeClosed("Command session is closed.")

    @contextmanager
    def _owner_only(self):
        """While direct workers run, only their owner can publish commands."""
        if self._writer is not None:
            raise RuntimeError("Command session already has an active owner.")
        self._writer = get_ident()
        try:
            yield
        finally:
            self._writer = None

    @contextmanager
    def _write_guard(self):
        self._require_open()
        _require_publication()
        if self._writer is not None and self._writer != get_ident():
            raise RuntimeError("Only the workflow owner can publish commands.")
        if self._writing:
            raise RuntimeError("Cannot nest writes in a command session.")
        self._writing = True
        try:
            yield
        finally:
            self._writing = False

    def _replay(self, command_id, request):
        self._require_open()
        _check_identifier(command_id, "Command ID")
        if command_id in self._accepted:
            original, state = self._receipt(command_id)
            if original != request:
                raise ValueError("Command ID already used for a different request.")
            return state
        return None

    def _receipt(self, command_id):
        entry = self._accepted[command_id]
        return entry.expand() if type(entry) is _SingleEdit else entry

    def accepted_change(self, command_id):
        entry = self._accepted.get(command_id)
        if entry is None:
            return None
        request, _ = self._receipt(command_id)
        if request[0] != "apply":
            raise ValueError("ID belongs to a different command kind.")
        return request[1]

    def _migration_branch(self, project_id, objects):
        staged = CommandSession(self.store._migration_branch(project_id, objects))
        staged._accepted = self._accepted.copy()
        staged._action_runs = self._action_runs.copy()
        staged._single_edits = self._single_edits
        staged._events = self._events.copy()
        staged._histories = self._histories.copy()
        history = self._histories.get(project_id)
        if history is not None:
            staged._histories[project_id] = _History(history.head, history.undo.copy(), history.redo.copy())
        return staged

    def _adopt_migration(self, staged):
        """Publish the prepared receipts and store under the owner's write guard."""
        self._require_open()
        if not self._writing:
            raise RuntimeError("Publication requires a command write guard.")
        self.store._adopt_migration(staged.store)
        self._accepted = staged._accepted
        self._single_edits = staged._single_edits
        self._histories = staged._histories
        self._events = staged._events

    def apply(self, command_id: str, change: ProjectChange):
        return self._apply_checked(command_id, change, nullcontext)

    def _apply_checked(self, command_id, change, guard):
        request = ("apply", change)
        previous = self._replay(command_id, request)
        if previous is not None:
            with guard():
                return previous
        return self._commit(command_id, change, request, guard=guard)

    def _commit(self, command_id, change, request, *, guard=nullcontext):
        from ..runtime.diagnostics import _phase
        with _phase("accept"):
            return self._publish(command_id, change, request, guard=guard)

    def _publish(self, command_id, change, request, *, before_publish=None, guard=nullcontext, credit=None):
        # Take one snapshot of both hooks before checking the shutdown boundary.
        validate, commit_guard = self._before_apply, self._commit_guard
        with self._write_guard():
            if validate is not None:
                validate(change)
            self._require_open()
            parameter = request[3] if request[0] == "action" else None
            if before_publish is None:
                with guard(), (commit_guard(change) if commit_guard else nullcontext()):
                    state = self.store._apply(change, action_parameter=parameter)
            else:
                # The durable writer enters its guard just before replacing HEAD.
                state = self.store._apply(change, before_publish, credit=credit, action_parameter=parameter)
            before = self.store.get(change.expected)
            self._record(command_id, request, before, state, action_run=change.run if request[0] == "action" else None)
            if request[0] == "action":
                self._action_changes[command_id] = self._shared(change)
            return state

    def _shared(self, change):
        """Keep receipts on the same immutable bytes as the accepted history."""
        run = change.run
        if run is not None:
            run = self.store.provenance.get(run.run_id, namespace=run.namespace)
        canonical = tuple(self.store.revisions.get(item.ref) for item in change.revisions)
        if run is change.run and all(a is b for a, b in zip(canonical, change.revisions)):
            return change
        return replace(change, revisions=canonical, run=run)

    def _record(self, command_id, request, before, state, *, action_run=None):
        if request[0] == "apply":
            change = request[1]
            if (len(change.revisions) == 1 and change.select == (change.revisions[0].ref,)
                    and not change.remove and change.run is None and change.restore_from is None
                    and change.expected == before.revision):
                item = self.store.revisions.get(change.revisions[0].ref)
                return self._record_single(command_id, before, state, item)
            request = ("apply", self._shared(change))
        elif request[0] == "action" and request[3] is not None:
            history = self.store.revisions
            parameter = history._parameter(request[3], {})
            request = (*request[:3], parameter)
            # Compact checkpoints restore action receipts after the scientific history.
            if parameter.fingerprint not in history._parameters:
                account = history._memory
                with account.stage((), (), parameters=(parameter,)) if account is not None else nullcontext():
                    history._parameters[parameter.fingerprint] = parameter
        if action_run is not None:
            self._action_runs[command_id] = self.store.provenance.get(action_run.run_id, namespace=action_run.namespace)
        self._record_entry(command_id, before, state, request[0], (request, state))

    def _command_run(self, command_id, request):
        if request[0] == "apply":
            return request[1].run
        return self._action_runs.get(command_id)

    def _record_single(self, command_id, before, state, item):
        self._record_entry(command_id, before, state, "apply", _SingleEdit(before.revision, state, item))
        self._single_edits += 1

    def _record_entry(self, command_id, before, state, kind, entry):
        key = before.revision.project_id
        history = self._histories.get(key)
        if history is None or history.head != before.revision:
            history = self._histories[key] = _History(before.revision)
        if kind == "undo":
            self._navigation_sources[command_id] = history.undo.pop()
            history.redo.append(before.revision)
        elif kind == "redo":
            self._navigation_sources[command_id] = history.redo.pop()
            history.undo.append(before.revision)
        else:
            if state._pages != before._pages:
                history.undo.append(before.revision)
            history.redo.clear()
        history.head = state.revision
        self._accepted[command_id] = entry
        self._events.append(ProjectChanged(command_id, before.revision, state.revision))


    def _navigate(self, direction, command_id, expected):
        request = (direction, expected)
        previous = self._replay(command_id, request)
        if previous is not None:
            return previous
        return self._commit(command_id, self._navigation_change(direction, expected), request)

    def _navigation_change(self, direction, expected):
        if self.store.current(expected.project_id).revision != expected:
            raise ProjectConflict("Stale project revision.")
        return ProjectChange(expected, restore_from=self._navigation_target(direction, expected))

    def _navigation_target(self, direction, expected):
        history = self._histories.get(expected.project_id)
        if history is None or history.head != expected:
            raise ValueError("Selection history unavailable for this state.")
        stack = history.undo if direction == "undo" else history.redo
        if not stack:
            raise ValueError(f"No selection to {direction}.")
        return stack[-1]

    def undo(self, command_id, expected):
        return self._navigate("undo", command_id, expected)

    def redo(self, command_id, expected):
        return self._navigate("redo", command_id, expected)

    def _offset(self, cursor):
        if type(cursor) is EventCursor:
            if cursor.offset > len(self._events) or self.event_cursor(cursor.offset) != cursor:
                raise CursorConflict("The cursor belongs to a different or longer command history.")
            return cursor.offset
        if type(cursor) is not int or not 0 <= cursor <= len(self._events):
            raise ValueError("Invalid event cursor.")
        return cursor

    def event_cursor(self, offset=None) -> EventCursor:
        """Create a portable cursor. Prefixes are derived lazily from accepted receipts."""
        end = len(self._events) if offset is None else self._offset(offset)
        with self._cursor_lock:
            if not self._prefixes:
                seed = sha256(b"scientific-core/event-cursor/1")
                _feed(seed, (self.store.namespace, self.store.storage_id))
                self._prefixes.append(seed.digest())
            slot = min(end // _CURSOR_STEP, len(self._prefixes) - 1)
            start, digest = slot * _CURSOR_STEP, self._prefixes[slot]
            if self._recent_cursor is not None and start < self._recent_cursor[0] <= end:
                start, digest = self._recent_cursor
            for i in range(start, end):
                event = self._events[i]
                request, state = self._receipt(event.command_id)
                digest = _event_digest(self.store, digest, event, request, state)
                if i + 1 == len(self._prefixes) * _CURSOR_STEP:
                    self._prefixes.append(digest)
            self._recent_cursor = end, digest
            return EventCursor(end, digest.hex())

    def events(self, cursor: int | EventCursor = 0) -> tuple[ProjectChanged, ...]:
        return tuple(self._events[self._offset(cursor):])

    def history(self, project_id, *, bookmark=None, limit=100):
        """Scan at most limit global receipts and return this project's entries in order."""
        self.store.current(project_id)
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Expected a page size between 1 and 10000.")
        start = 0 if bookmark is None else self._offset(_read_bookmark(bookmark, project_id, False))
        total = len(self._events)
        end = min(start + limit, total)
        entries = self._history_entries(project_id, start, end)
        return HistoryPage(entries, _bookmark(project_id, self.event_cursor(end)), end < total)

    def _history_entries(self, project_id, start, end):
        entries = []
        for index in range(start, end):
            event = self._events[index]
            if event.after.project_id != project_id:
                continue
            entry = self._accepted[event.command_id]
            if type(entry) is _SingleEdit:
                changed = self.store.get(event.before)._pages != entry.state._pages
                entries.append(HistoryEntry(event.command_id, "apply", event.before, event.after, changed))
                continue
            request, state = entry
            kind = request[0]
            action = request[1] if kind == "action" else None
            change = request[1] if kind == "apply" else None
            target = change.restore_from if change is not None else self._navigation_sources.get(event.command_id)
            run = self._command_run(event.command_id, request)
            changed = self.store.get(event.before)._pages != state._pages
            entries.append(HistoryEntry(event.command_id, "restore" if kind == "apply" and target else kind,
                                        event.before, event.after, changed, target, action,
                                        run.run_id if run is not None else None,
                                        run.namespace if run is not None else None))
        return tuple(entries)

    def _navigation_targets(self, revision):
        history = self._histories.get(revision.project_id)
        if history is None or history.head != revision:
            return None, None
        return (history.undo[-1].number if history.undo else None,
                history.redo[-1].number if history.redo else None)

    def resume(self, project_id, bookmark, *, allow_legacy=False):
        """Resume a saved filter. Confirm a numeric offset only after checking its source."""
        self._require_open()
        cursor = _read_bookmark(bookmark, project_id, allow_legacy)
        if type(cursor) is int and not 0 <= cursor <= len(self._events):
            raise BookmarkError("invalid")
        return self.subscribe(project_id, cursor=cursor)

    def subscribe(self, project_id=None, *, cursor=0):
        self._require_open()
        offset = self._offset(cursor)
        if project_id is not None:
            _check_identifier(project_id, "Project ID")
        subscription = EventSubscription(self.events, self.event_cursor(offset), project_id,
                                         cursor_at=self.event_cursor)
        self._subscriptions.add(subscription)
        return subscription
