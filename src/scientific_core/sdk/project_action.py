"""A single registered action prepared under UARM and published by the project owner."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from math import isfinite
from threading import get_ident

from ..lifecycle import ScopeClosed
from ..project import _prepare_only
from ..tasks import Status


@dataclass(frozen=True, slots=True)
class ActionProgress:
    command_id: str
    phase: str
    progress: float
    error: str = ""
    blocked_by: str | None = None


class ProjectActionTask:
    """Single-owner handle returned by ProjectSession.start_action."""

    def __init__(self, command_id, previous):
        self._id = command_id
        self._owner = get_ident()
        self._saved = previous
        self._terminal = None if previous is None else ActionProgress(command_id, "committed", 1)
        self._scope = None

    def _start(self, project, group, app, request, work, slots, memory_bytes, timeout):
        if timeout is not None and (type(timeout) not in (int, float) or not isfinite(timeout) or timeout < 0):
            raise ValueError("Invalid action timeout.")
        self._project = project
        self._scope = group._scope
        self._request = request
        app._bind_history(group._host)
        account = app._history_memory
        self._account = account if account.host is group._host else None
        self._requested_bytes = memory_bytes
        if self._account is not None and type(memory_bytes) is int:
            account.check_request(memory_bytes)
        self._credit = None
        measure = self._account.result_size if self._account is not None else None
        self._manager = group.queue(max_outstanding=1, max_results=1, result_size=measure)
        app.actions._track(self._id, self._scope)
        self._scope.defer(self._detach)

        def execute(_context):
            with _prepare_only():
                return work()

        self._manager.submit(self._id, execute, slots=slots, memory_bytes=memory_bytes, timeout=timeout)

    def _detach(self):
        self._manager = self._project = self._request = self._credit = self._account = None

    def _active(self):
        if get_ident() != self._owner:
            raise RuntimeError("Only the action owner can drive this task.")
        if self._scope is None or self._scope.closed:
            raise ScopeClosed("Background action is closed.")
        return self._manager

    def poll(self):
        """Dispatch or collect work and return progress. A ready edit remains private."""
        if self._terminal is not None:
            return self._terminal
        manager = self._active()
        if self._account is not None and manager.get(self._id).status is Status.PENDING:
            try:
                self._account.check_request(self._requested_bytes)
            except MemoryError:
                manager.cancel(self._id)
                self.close()
                raise
        manager.poll()
        task = manager.get(self._id)
        blocked = manager.resources().blocked_by if task.status is Status.PENDING else None
        phase = "ready" if task.status is Status.SUCCEEDED else task.status.value
        update = ActionProgress(self._id, phase, task.progress, task.error, blocked)
        if task.status in (Status.CANCELLED, Status.FAILED):
            self._terminal = update
            self.close()
        return update

    def cancel(self):
        """Signal a running worker or discard a queued or ready edit. Poll until settled."""
        if self._terminal is not None:
            return
        manager = self._active()
        task = manager.get(self._id)
        if task.status is Status.SUCCEEDED:
            self._terminal = ActionProgress(self._id, "cancelled", task.progress)
            self.close()
        elif task.status in (Status.PENDING, Status.RUNNING):
            manager.cancel(self._id)
            if task.status is Status.PENDING:
                self.poll()

    def commit(self):
        """Check the request again, then publish the exact prepared edit and its receipt."""
        if self._saved is not None:
            return self._saved
        if self._terminal is not None:
            if self._terminal.phase == "cancelled":
                raise CancelledError("Action cancelled.")
            raise ValueError("Action preparation failed.")
        manager = self._active()
        if manager.get(self._id).status is not Status.SUCCEEDED:
            raise ValueError("Poll until the action is ready before committing.")
        request = self._request
        _, action_id, expected, parameters = request
        journal = self._project._action_journal(expected)
        app = journal.app
        with app.commands._write_guard():
            previous = app.commands._replay(self._id, request)
            if previous is None:
                app.actions._validate(action_id, expected, parameters)
        # Host callbacks can close the view or cancel even during validation.
        self._active()
        if previous is None:
            change = manager.result(self._id)
            if self._credit is None:
                self._credit = manager._charge_to_scope(self._id, self._scope)
            previous = journal._commit_command(self._id, change, request, None, scope=self._scope,
                                               credit=self._credit)
        self._saved = previous
        self._terminal = ActionProgress(self._id, "committed", 1)
        self.close()
        return previous

    def close(self):
        """Discard uncommitted work and wait for the actual worker exit."""
        if self._scope is not None:
            self._scope.close()
