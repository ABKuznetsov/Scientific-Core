"""Prepare project edits on a managed worker and inspect them on the owner thread."""

from dataclasses import dataclass, replace

from ..lifecycle import ScopeClosed
from ..persistence.journal import JournalCommitUnknown
from ..persistence.storage import DirectorySyncError, _destination
from ..project import ProjectChange, ProjectConflict, ProjectDiff, _inline_bytes
from ..tasks import LatestPreview
from .preview_recovery import (_PreviewRetry, _array_basis, _check_array_basis, _read_retry,
                               _rebase_retry, _save_retry)


@dataclass(frozen=True, slots=True)
class ProjectPreview:
    change: ProjectChange
    diff: ProjectDiff
    command_id: str | None = None


class ProjectPreviewQueue:
    """Keep the latest request for one view. Create with ProjectSession.preview_queue."""

    def __init__(self, project, group):
        self._project = project
        self._group = group
        self._scope = group._scope
        self._proposal_scope = None
        account = project._active().app._history_memory
        self._account = account if account.host is group._host else None
        measure = self._account.result_size if self._account is not None else _inline_bytes
        self._queue = self._scope.own(LatestPreview(resource_group=group, result_size=measure))
        self._requested_bytes = 0
        self._request_id = None
        self._ready = None
        self._scope.on_stop(self._detach)

    def _detach(self):
        self._request_id = None
        self._ready = None
        self._project = self._proposal_scope = self._group = self._account = None

    def _proposal(self, proposal):
        ready = self._ready
        if ready is None or proposal is not ready[0]:
            raise ProjectConflict("This preview is no longer available for a decision.")
        return ready[1:]

    def _discard_proposal(self):
        scope = self._proposal_scope
        self._ready = self._proposal_scope = None
        if scope is not None:
            scope.close()

    def _active(self):
        project = self._project
        if project is None or self._scope.closed:
            raise ScopeClosed("Project preview queue is closed.")
        return project

    @property
    def busy(self):
        """True while work or a result is waiting for the owner to poll."""
        return not self._scope.closed and self._queue.busy

    def request(self, work, *, memory_bytes=0, timeout=None, max_slots=1):
        """Run work(context, base_state) for the selection captured at submission."""
        project = self._active()
        if not callable(work):
            raise TypeError("Expected work(context, base_state).")
        base = project.current()
        if self._account is not None and type(memory_bytes) is int:
            self._account.check_request(memory_bytes)

        def prepare(context):
            change = work(context, base)
            if type(change) is not ProjectChange:
                raise TypeError("Preview work must return a ProjectChange.")
            if change.expected != base.revision:
                raise ValueError("Preview work must target the captured revision.")
            return change

        request_id = self._queue.request(prepare, memory_bytes=memory_bytes, timeout=timeout, max_slots=max_slots)
        self._discard_proposal()
        self._proposal_scope = self._scope.child()
        self._requested_bytes = memory_bytes
        self._request_id = request_id
        return request_id

    def poll(self):
        """Collect a finished edit and compare it with the current project on the owner thread."""
        project = self._active()
        scope = self._proposal_scope
        if self._account is not None and self._queue.waiting:
            try:
                self._account.check_request(self._requested_bytes)
            except MemoryError:
                self.cancel()
                raise
        credit = None

        def retain(size):
            nonlocal credit
            credit = self._group._own_result(scope, size, transfer=True)

        result = self._queue._poll(retain)
        if result is None or result.request_id != self._request_id:
            return None
        try:
            if result.error is not None:
                return result
            change = result.value
            proposal = ProjectPreview(change, project.preview_change(change))
            basis = _array_basis(project._active().app, change)
            with self._scope._guard():
                if result.request_id != self._request_id:
                    return None
                self._ready = (proposal, scope, None, basis, credit)
            return replace(result, value=proposal)
        finally:
            if self._ready is None and self._proposal_scope is scope:
                self._discard_proposal()

    def review_recovery(self, path):
        """Show a stored edit on the current revision when its inputs still match."""
        project = self._active()
        journal = project._active()
        path = _destination(path)
        retry, digest = _read_retry(path)
        change, verified_refs = _rebase_retry(retry, journal, project.current())
        proposal = ProjectPreview(change, project._preview_change(change, extra_refs=verified_refs), retry.command_id)
        basis = _array_basis(journal.app, change)
        self.cancel()
        with self._scope._guard():
            scope = self._scope.child()
            try:
                credit = self._group._own_result(scope, _inline_bytes(change))
            except BaseException:
                scope.close()
                raise
            self._proposal_scope = scope
            self._ready = (proposal, scope, (path, digest, verified_refs), basis, credit)
        return proposal

    def accept(self, proposal, *, command_id):
        """Commit the exact proposal issued by this queue for its current request."""
        project = self._active()
        scope, recovery, basis, credit = self._proposal(proposal)
        if recovery is not None:
            raise ProjectConflict("Confirm this review through save_acceptance first.")
        change = proposal.change
        journal = project._writable(change.expected)
        if project.current().revision != change.expected:
            raise ProjectConflict("The preview targets an older project revision.")
        # A rejection, replacement or shutdown before HEAD publication closes
        # this scope. The journal checks it again at the actual write boundary.
        position = journal.position
        try:
            state = journal._apply(command_id, change, None, scope=scope, credit=credit,
                                   validate=lambda: _check_array_basis(journal.app, change, basis))
        except JournalCommitUnknown as error:
            error.preview_retry = _PreviewRetry(journal._root, position, command_id, change, array_basis=basis)
            raise
        self._discard_proposal()
        return state

    def reject(self, proposal):
        """Discard the displayed proposal without editing the project."""
        self._active()
        self._proposal(proposal)
        self._discard_proposal()

    def save_acceptance(self, proposal, path, *, command_id):
        """Confirm the shown edit in a durable file for later project publication."""
        project = self._active()
        scope, recovery, basis, _ = self._proposal(proposal)
        previous_digest = None
        verified_refs = ()
        if recovery is not None:
            reviewed_path, previous_digest, verified_refs = recovery
            if _destination(path) != reviewed_path or command_id != proposal.command_id:
                raise ProjectConflict("Use the reviewed recovery path and original command ID.")
        change = proposal.change
        journal = project._writable(change.expected)
        project._preview_change(change, extra_refs=verified_refs)
        journal.app.commands._replay(command_id, ("apply", change))
        retry = _PreviewRetry(journal._root, journal.position, command_id, change, array_basis=basis)
        try:
            _save_retry(path, retry, journal, scope, previous_digest=previous_digest, confirm=True)
        except DirectorySyncError:
            # The file was placed. Its confirmation remains with the caller.
            self._discard_proposal()
            raise
        self._discard_proposal()

    def cancel(self):
        """Discard the current proposal and cancel outstanding calculations."""
        self._active()
        self._queue.cancel()
        self._request_id = None
        self._discard_proposal()

    def close(self):
        """Cancel and drain the queue, then release its resource group."""
        self._scope.close()
