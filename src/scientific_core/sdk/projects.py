"""One project in a local journal. The journal remains the only writer."""

from weakref import WeakSet

from ..events import EventSubscription, _bookmark, _read_bookmark
from ..identity import ProjectRevision
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..project import ProjectChange, _require_publication


class ProjectSession:
    """Single-owner view returned by Application or borrowed from a SessionJournal."""

    def __init__(self, journal, project_id, *, bookmark=None, read_only=False, _owner=False):
        if type(read_only) is not bool:
            raise TypeError("Expected a boolean read-only flag.")
        _check_identifier(project_id, "Project ID")
        journal._require_open()
        journal.app.store.current(project_id)
        journal._require_clean_project(journal.app.lifecycle)
        commands = journal.app.commands
        cursor = commands.event_cursor(0) if bookmark is None else _read_bookmark(bookmark, project_id, False)
        commands._offset(cursor)
        self._bookmark = _bookmark(project_id, cursor)
        self._id = project_id
        self._read_only = read_only
        self._owner = _owner
        self._journal = journal
        self._subscriptions = WeakSet()
        self._scope = journal.app.lifecycle if _owner else journal._project_scope()
        self._scope.on_stop(self._detach)

    def _detach(self):
        # A retained closed view must not keep the entire application history alive.
        for subscription in tuple(self._subscriptions):
            subscription.close()
        self._subscriptions.clear()
        self._journal = None

    @property
    def lifecycle(self):
        """Own resources that must stop when this view or its journal closes."""
        return self._scope

    def close(self):
        """Release this view, and its journal only for standalone project sessions."""
        journal = self._journal
        if journal is None:
            return
        if self._owner:
            journal.close()
        else:
            self._scope.close()

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *exc):
        self.close()

    def status(self):
        """Local snapshot, without probing disk or advancing history."""
        journal = self._journal
        phase = self._scope.status()["phase"]
        result = {"project_id": self._id, "phase": phase, "read_only": self._read_only,
                  "owner": self._owner, "revision": None, "position": None, "undo": None, "redo": None}
        if phase != "open" or journal is None:
            return result
        result["position"] = journal.position
        if journal._uncertain:
            result["phase"] = "reopen_required"
        elif journal._has_pending():
            result["phase"] = "pending_edits"
        else:
            revision = journal.app.store.current(self._id).revision
            result["revision"] = revision.number
            result["undo"], result["redo"] = journal.app.commands._navigation_targets(revision)
        return result

    def _active(self):
        journal = self._journal
        if journal is None or self._scope.closed:
            raise ScopeClosed("Project view is closed.")
        journal._require_clean_project(self._scope)
        return journal

    def _check(self, revision):
        if type(revision) is not ProjectRevision:
            raise TypeError("Expected a project revision.")
        if revision.project_id != self._id:
            raise ValueError("Revision belongs to another project.")

    def object_id(self, local_id):
        return self._active().app.store.object_id(local_id)

    def current(self):
        return self._active().app.store.current(self._id)

    def action_catalog(self):
        """Snapshot available operations, their schemas and a matching event bookmark."""
        app = self._active().app
        with app.commands._write_guard():
            state = app.store.current(self._id)
            actions, schemas = app.actions._catalog_for(state, self._read_only)
            self._active()
            return {"format": 1, "project_id": self._id, "revision": state.revision.number,
                    "read_only": self._read_only, "actions": actions, "schemas": schemas,
                    "placements": app.presentation.placements(),
                    "bookmark": _bookmark(self._id, app.commands.event_cursor())}

    def _action_journal(self, expected):
        journal = self._writable(expected)
        # Reject a stale handle before calling host code, including on receipt lookup.
        # Publication checks HEAD again under the writer lock.
        with journal.app.commands._write_guard():
            journal._require_current()
        self._active()
        return journal

    def invoke(self, action_id, command_id, expected, parameters=None):
        """Validate a host action and publish its receipt and prepared edit together."""
        journal = self._action_journal(expected)
        request, previous, change = journal.app.actions._prepare(
            action_id, command_id, expected, parameters)
        if previous is not None:
            return previous
        self._active()
        return journal._commit_command(command_id, change, request, None, scope=self._scope)

    def start_action(self, action_id, command_id, expected, parameters=None, *,
                     host=None, limits=None, slots=1, memory_bytes=0, timeout=None):
        """Schedule a registered worker-safe action. Only the owner can commit its result."""
        from .project_action import ProjectActionTask

        journal = self._action_journal(expected)
        app = journal.app
        with app.commands._write_guard():
            request, previous, work = app.actions._plan(
                action_id, command_id, expected, parameters, background=True)
        self._active()
        task = ProjectActionTask(command_id, previous)
        if previous is not None:
            return task
        if host is None and app._history_memory is not None:
            host = app._history_memory.host
        group = app._resources(self._scope, host, limits)
        try:
            with group._scope._guard():
                task._start(self, group, app, request, work, slots, memory_bytes, timeout)
        except BaseException:
            group.close()
            raise
        return task

    def _events(self, offset):
        # A host may have edited a different project in memory since the last poll.
        return self._active().app.commands.events(offset)

    def subscribe(self, *, bookmark=None):
        """Follow future confirmed events or resume a catalog or subscriber bookmark."""
        commands = self._active().app.commands
        cursor = (commands.event_cursor() if bookmark is None else
                  _read_bookmark(bookmark, self._id, False))
        commands._offset(cursor)
        with self._scope._guard():
            subscription = EventSubscription(self._events, cursor, self._id,
                                             cursor_at=commands.event_cursor)
            self._subscriptions.add(subscription)
            return subscription

    def read(self, local_id, *, at=None):
        """Return the selected immutable object revision at the requested state."""
        store = self._active().app.store
        key = store.object_id(local_id)
        if at is None:
            ref = store.selected(self._id, key)
        else:
            self._check(at)
            ref = next((r for page in store.get(at)._pages for r in page if r.object_id == key), None)
            if ref is None:
                raise KeyError(key)
        return store.revisions.get(ref)

    def compare(self, before, after=None):
        store = self._active().app.store
        self._check(before)
        if after is None:
            after = store.current(self._id).revision
        self._check(after)
        return store.compare(before, after)

    def preview_change(self, change):
        """Validate a proposed edit and return its selection diff before publication."""
        return self._preview_change(change)

    def _preview_change(self, change, *, extra_refs=()):
        if type(change) is not ProjectChange:
            raise TypeError("Expected a ProjectChange.")
        self._check(change.expected)
        journal = self._active()
        app = journal.app
        with app.commands._write_guard():
            diff = app.store._preview_change(change)
            app._check_acceptance(change, extra_refs=extra_refs)
            journal._require_current()
            self._active()
            return diff

    def preview_queue(self, host=None, *, limits=None):
        """Create a queue. Its first host also accounts for previously unbound store history."""
        from .project_preview import ProjectPreviewQueue

        app = self._active().app
        if host is None and app._history_memory is not None:
            host = app._history_memory.host
        group = app._resources(self._scope, host, limits)
        try:
            with group._scope._guard():
                app._bind_history(group._host)
                return ProjectPreviewQueue(self, group)
        except BaseException:
            group.close()
            raise

    def bookmark(self):
        """Return an independent JSON token for the next history page."""
        self._active()
        return self._bookmark.copy()

    def history(self, *, limit=100):
        """Advance the view's own cursor. Empty filtered pages can have more history."""
        commands = self._active().app.commands
        page = commands.history(self._id, bookmark=self._bookmark, limit=limit)
        self._bookmark = page.bookmark.copy()
        return page

    def history_window(self, *, before=None, limit=100):
        """Read the last N global receipts before a local offset, without advancing a bookmark.

        Entries are filtered to this project and ordered oldest first. Pass next_before
        to read an earlier window in this same session, even after new commands arrive.
        """
        journal = self._active()
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Expected a page size between 1 and 10000.")
        end = journal._cursor if before is None else before
        if type(end) is not int or not 0 <= end <= journal._cursor:
            raise ValueError("Invalid local history offset.")
        start = max(0, end - limit)
        entries = journal.app.commands._history_entries(self._id, start, end)
        return dict(entries=entries, scanned=end - start, next_before=start or None)

    def command_receipt(self, command_id):
        """Find a committed command of this project at the verified journal position."""
        from ..persistence.journal import JournalReceipt

        receipt = self._committed(command_id)
        if receipt is not None:
            return JournalReceipt(command_id, receipt[0])

    def command_run(self, command_id):
        """Return the recorded run for a committed command, or None if no link exists."""
        receipt = self._committed(command_id)
        if receipt is not None:
            return receipt[1]

    def _committed(self, command_id):
        _check_identifier(command_id, "Command ID")
        journal = self._active()
        commands = journal.app.commands
        with commands._write_guard():
            journal._require_current()
            self._active()
            if command_id not in commands._accepted:
                return None
            request, state = commands._receipt(command_id)
            if state.revision.project_id == self._id:
                return state.revision, commands._command_run(command_id, request)

    def retry_preview(self, retry):
        """Publish a confirmed preview from memory or from a saved recovery file."""
        from .preview_recovery import _PreviewRetry, _check_array_basis, _load_retry
        from ..persistence.journal import JournalCommitUnknown
        from ..project import ProjectConflict

        if type(retry) is not _PreviewRetry:
            self._active()
            if self._read_only:
                raise PermissionError("This project view is read-only.")
            retry = _load_retry(retry)
        change = retry.change
        journal = self._writable(change.expected)
        if journal._root != retry.directory:
            raise ProjectConflict("The preview was confirmed for another journal.")

        commands = journal.app.commands
        with commands._write_guard():
            journal._require_current()
            self._active()
            previous = commands._replay(retry.command_id, ("apply", change))
            if previous is not None:
                return previous
            if journal.position != retry.base_position:
                raise ProjectConflict("The journal has advanced since preview confirmation.")

        # The durable writer checks the base revision, permissions and HEAD
        # again when publishing. No worker or preview queue is needed here.
        try:
            return journal._apply(retry.command_id, change, None, scope=self._scope,
                                  validate=lambda: _check_array_basis(journal.app, change, retry.array_basis))
        except JournalCommitUnknown as error:
            error.preview_retry = retry
            raise

    def scan_preview_recovery(self, directory):
        """Find confirmed previews and compare their command IDs with the journal."""
        entries, _, _ = self._scan_preview_recovery(directory)
        return entries

    def upgrade_preview_recovery(self, path):
        """Attach review evidence to a legacy confirmation while its original history is available."""
        from .preview_recovery import _read_retry, _rebase_retry, _save_retry
        from ..persistence.storage import _destination
        from ..project import ProjectConflict

        self._active()
        if self._read_only:
            raise PermissionError("This project view is read-only.")
        path = _destination(path)
        retry, digest = _read_retry(path)
        journal = self._writable(retry.change.expected)
        if retry.directory != journal._root:
            raise ProjectConflict("The confirmation belongs to another journal.")

        commands = journal.app.commands
        with commands._write_guard():
            journal._require_current()
            if commands._replay(retry.command_id, ("apply", retry.change)) is not None:
                return False
            if retry.review_basis is not None:
                return False
            # Validate the original base and the current data. Keep the saved
            # edit on its original revision until the owner reviews it again.
            _rebase_retry(retry, journal, self.current())
            _save_retry(path, retry, journal, self._scope, previous_digest=digest)
        return True

    def _scan_preview_recovery(self, directory):
        from .preview_recovery import _scan_retries

        journal = self._active()
        with journal.app.commands._write_guard():
            journal._require_current()
            report = _scan_retries(directory, journal, self._id)
            journal._require_current()
            self._active()
            return report

    def recover_pending_previews(self, directory):
        """Publish an eligible preview and remove files with verified receipts."""
        from .preview_recovery import _read_retry, _remove_committed_retries
        from ..project import ProjectConflict

        journal = self._active()
        if self._read_only:
            raise PermissionError("This project view is read-only.")
        _require_publication()
        entries, candidate, committed = self._scan_preview_recovery(directory)
        if candidate is not None:
            path, digest = candidate
            retry, actual = _read_retry(path)
            if actual != digest:
                raise ProjectConflict("The preview recovery file changed after discovery.")
            self.retry_preview(retry)
            # A successful commit advances HEAD and can make other files stale.
            entries, _, committed = self._scan_preview_recovery(directory)
        return _remove_committed_retries(entries, committed, journal, self._id, self._scope)

    def _writable(self, expected):
        _require_publication()
        journal = self._active()
        if self._read_only:
            raise PermissionError("This project view is read-only.")
        self._check(expected)
        return journal

    def _write(self, kind, command_id, expected, change=None):
        journal = self._writable(expected)
        if change is not None:
            return journal._apply(command_id, change, None, scope=self._scope)
        return journal._navigate(kind, command_id, expected, None, scope=self._scope)

    def apply(self, command_id, change):
        if type(change) is not ProjectChange:
            raise TypeError("Expected a ProjectChange.")
        return self._write("apply", command_id, change.expected, change)

    def publish_result(self, command_id, change, *, expected_position, authorize, cancelled=None):
        """Publish a prepared result once, against both the input revision and journal position."""
        from concurrent.futures import CancelledError
        from ..persistence.journal import JournalPositionConflict, _validate_position

        if type(change) is not ProjectChange or not callable(authorize):
            raise TypeError("Expected a project change and an authorization predicate.")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("Expected a cancellation predicate.")
        _validate_position(expected_position)
        journal = self._writable(change.expected)
        commands = journal.app.commands

        def check():
            if cancelled is not None and cancelled():
                raise CancelledError()
            if authorize(change) is not True:
                raise PermissionError("Result publication denied.")
            if cancelled is not None and cancelled():
                raise CancelledError()
            self._active()

        validate = journal.app.permissions._pin(check)
        with commands._write_guard():
            previous = commands._replay(command_id, ("apply", change))
            if previous is not None:
                # A lost reply can outlive compaction. Never flush on this path.
                journal._require_current()
                validate()
                return previous
            if journal.position != expected_position:
                raise JournalPositionConflict("Result belongs to another journal position.")
            validate()
        return journal._apply(command_id, change, None, scope=self._scope, validate=validate)

    def restore(self, command_id, expected, target):
        """Restore a prior selection as a new undoable command without erasing any branch."""
        self._check(target)
        return self.apply(command_id, ProjectChange(expected, restore_from=target))

    def undo(self, command_id, expected):
        return self._write("undo", command_id, expected)

    def redo(self, command_id, expected):
        return self._write("redo", command_id, expected)
