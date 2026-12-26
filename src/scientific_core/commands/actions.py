"""Discoverable project actions shared by command-line and presentation clients."""

from collections.abc import Callable
from dataclasses import asdict, dataclass

from ..identity import ProjectRevision, SchemaRef
from ..identity.keys import _check_identifier
from ..project import ProjectChange, ProjectConflict
from ..revisions import Snapshot
from ..schema import ValidationStatus


@dataclass(frozen=True, slots=True)
class Action:
    action_id: str
    title: str
    parameters: SchemaRef | None = None

    def __post_init__(self):
        _check_identifier(self.action_id, "Action ID")
        if type(self.title) is not str or not self.title.strip():
            raise ValueError("An action needs a title.")
        if self.parameters is not None and type(self.parameters) is not SchemaRef:
            raise TypeError("Expected a parameter schema.")


@dataclass(frozen=True, slots=True)
class _Registration:
    action: Action
    prepare: Callable
    available: Callable | None
    background: bool


class ActionRegistry:
    def __init__(self, commands, schemas):
        self._commands = commands
        self._schemas = schemas
        self._actions = {}
        self._inflight = set()

    def register(self, action, prepare, *, available=None, background=False):
        """Opt in to background preparation only for worker-safe handlers."""
        if type(action) is not Action or not callable(prepare):
            raise TypeError("Expected an action and preparation function.")
        if available is not None and not callable(available):
            raise TypeError("Expected an availability predicate.")
        if type(background) is not bool:
            raise TypeError("Expected a boolean background flag.")
        registration = _Registration(action, prepare, available, background)
        previous = self._actions.setdefault(action.action_id, registration)
        if (previous.action != action or previous.prepare is not prepare or previous.available is not available
                or previous.background != background):
            raise ValueError("Conflicting action registration.")

    def catalog(self):
        return [asdict(self._actions[key].action) for key in sorted(self._actions)]

    def available(self, action_id, state):
        predicate = self._actions[action_id].available
        return predicate is None or predicate(state) is True

    def _catalog_for(self, state, read_only):
        """Evaluate availability on one selection without running any preparation."""
        actions, required = [], set()
        for key in sorted(self._actions):
            registration = self._actions[key]
            action = registration.action
            reason = "read_only" if read_only else None
            if action.parameters is not None:
                required.add(action.parameters)
                status = self._schemas.availability(action.parameters)
                if reason is None and status != "available":
                    reason = status
            if reason is None and not self.available(key, state):
                reason = "unavailable"
            actions.append({**asdict(action), "enabled": reason is None, "reason": reason,
                            "background": registration.background})
        return actions, self._schemas._catalog(required)

    def invoke(self, action_id, command_id, expected: ProjectRevision, parameters: Snapshot | None = None):
        request, previous, change = self._prepare(action_id, command_id, expected, parameters)
        if previous is not None:
            return previous
        return self._commands._commit(command_id, change, request)

    def _prepare(self, action_id, command_id, expected, parameters):
        """Share validation and replay between memory and journal publication."""
        with self._commands._write_guard():
            request, previous, work = self._plan(action_id, command_id, expected, parameters)
            return request, previous, None if previous is not None else work()

    def _plan(self, action_id, command_id, expected, parameters, *, background=False):
        """Capture the immutable arguments on the owner under the command write guard."""
        _check_identifier(action_id, "Action ID")
        registration = self._actions[action_id]
        if type(expected) is not ProjectRevision:
            raise TypeError("Expected a project revision.")
        if parameters is not None and type(parameters) is not Snapshot:
            raise TypeError("Expected a parameter snapshot.")
        request = ("action", action_id, expected, parameters)
        previous = self._commands._replay(command_id, request)
        if previous is not None:
            return request, previous, None
        if command_id in self._inflight:
            raise ProjectConflict("This action command is already in progress.")
        if background and not registration.background:
            raise ValueError("This action does not support background preparation.")
        state = self._validate(action_id, expected, parameters)

        def work():
            change = registration.prepare(state, parameters)
            if type(change) is not ProjectChange or change.expected != expected:
                raise ValueError("Action prepared a change for another state.")
            return change

        return request, None, work

    def _track(self, command_id, scope):
        """Keep the ID reserved through cancellation until the worker has exited."""
        if command_id in self._inflight:
            raise ProjectConflict("This action command is already in progress.")
        self._inflight.add(command_id)
        scope.defer(lambda: self._inflight.discard(command_id))

    def _validate(self, action_id, expected, parameters):
        action = self._actions[action_id].action
        state = self._commands.store.current(expected.project_id)
        if state.revision != expected:
            raise ProjectConflict("The action targets a stale project state.")
        if not self.available(action_id, state):
            raise ValueError("Action unavailable in this project state.")
        if (parameters.schema if parameters is not None else None) != action.parameters:
            raise ValueError("Action parameter schema mismatch.")
        if parameters is not None and self._schemas.validate(parameters) is not ValidationStatus.VALID:
            raise ValueError("Action parameters did not pass structural validation.")
        return state
