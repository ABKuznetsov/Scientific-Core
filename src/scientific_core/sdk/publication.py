"""Host-issued proposals for project-scoped acceptance by trusted SDK participants."""
from threading import Lock
from uuid import uuid4

from ..identity.keys import _check_identifier
from ..project import ProjectChange
from .activation import _CommitOperation


class ProjectPublications:
    def __init__(self, application):
        self._commands = application.commands
        self._audit = application.audit
        self._lock = Lock()
        self._pending = {}
        application.activation.register("project-results", lambda scope: {"accept": _CommitOperation(self._accept)})

    def propose(self, command_id, change):
        """Keep the exact host-prepared change until discarded, including for idempotent retries."""
        _check_identifier(command_id, "Command ID")
        if type(change) is not ProjectChange:
            raise TypeError("Expected a host-prepared ProjectChange.")
        token = uuid4().hex
        with self._lock:
            self._pending[token] = (command_id, change)
        return token

    def discard(self, token):
        with self._lock:
            self._pending.pop(token, None)

    def _accept(self, ticket, guard, project_id, token):
        with self._lock:
            entry = self._pending.get(token)
            if entry is None or entry[1].expected.project_id != project_id:
                raise PermissionError("Proposal unavailable for this project.")
            command_id, change = entry
            self._audit._record("command.requested", ticket, command_id)
            try:
                result = self._commands._apply_checked(command_id, change, guard)
            except BaseException:
                self._audit._record("command.rejected", ticket, command_id)
                raise
            self._audit._record("command.accepted", ticket, command_id)
            return result
