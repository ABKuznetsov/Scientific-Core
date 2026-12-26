"""Notifications of accepted project commands, ordered within one session."""

from base64 import b64decode, b64encode
from dataclasses import dataclass
import re

from ..identity import NamespaceId, ProjectRevision


@dataclass(frozen=True, slots=True)
class ProjectChanged:
    command_id: str
    before: ProjectRevision
    after: ProjectRevision


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """Portable receipt metadata. Payloads and handler arguments stay in the store."""
    command_id: str
    kind: str
    before: ProjectRevision
    after: ProjectRevision
    selection_changed: bool
    restore_from: ProjectRevision | None = None
    action_id: str | None = None
    run_id: str | None = None
    run_namespace: NamespaceId | None = None


@dataclass(frozen=True, slots=True)
class HistoryPage:
    entries: tuple[HistoryEntry, ...]
    bookmark: dict
    has_more: bool


class CursorConflict(ValueError):
    """A portable cursor cannot be resumed on this command history."""


class BookmarkError(ValueError):
    """The saved subscription is invalid or requires owner confirmation."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(f"Cannot resume subscription ({reason}).")


def _read_bookmark(bookmark, project_id, allow_legacy):
    if type(allow_legacy) is not bool:
        raise TypeError("Expected a boolean legacy flag.")
    if type(bookmark) is int:
        if not allow_legacy:
            raise BookmarkError("legacy")
        return bookmark
    if (type(bookmark) is not dict or set(bookmark) != {"version", "project_id", "cursor"}
            or type(bookmark["version"]) is not int or bookmark["version"] != 1):
        raise BookmarkError("invalid")
    if bookmark["project_id"] != project_id:
        raise BookmarkError("filter")
    token = bookmark["cursor"]
    if type(token) is not str or len(token) != 60:
        raise BookmarkError("invalid")
    try:
        raw = b64decode(token, validate=True)
        if b64encode(raw).decode("ascii") != token:
            raise ValueError
        return EventCursor.decode(raw)
    except ValueError:
        raise BookmarkError("invalid") from None


@dataclass(frozen=True, slots=True)
class EventCursor:
    """A position bound to the accepted prefix of a session's global command log."""
    offset: int
    digest: str

    def __post_init__(self):
        if (type(self.offset) is not int or not 0 <= self.offset < 2**64
                or type(self.digest) is not str or not re.fullmatch("[0-9a-f]{64}", self.digest)):
            raise ValueError("Invalid event cursor.")

    def encode(self) -> bytes:
        return b"SC1" + self.offset.to_bytes(8, "big") + bytes.fromhex(self.digest)

    @classmethod
    def decode(cls, payload):
        if type(payload) is not bytes or len(payload) != 43 or not payload.startswith(b"SC1"):
            raise ValueError("Invalid event cursor encoding.")
        return cls(int.from_bytes(payload[3:11], "big"), payload[11:].hex())


def _bookmark(project_id, cursor):
    return {"version": 1, "project_id": project_id,
            "cursor": b64encode(cursor.encode()).decode("ascii")}


class EventSubscription:
    """Independent pull cursor over the command session's ordered event log."""

    def __init__(self, read, cursor, project_id, *, cursor_at=None):
        self._read = read
        self._cursor = cursor
        self._cursor_at = cursor_at
        self._project_id = project_id

    @property
    def cursor(self):
        return self._cursor

    def bookmark(self):
        """Return a JSON value binding the last poll to its project filter and history."""
        if type(self._cursor) is not EventCursor:
            raise BookmarkError("legacy")
        return _bookmark(self._project_id, self._cursor)

    def poll(self):
        if self._read is None:
            raise ValueError("Subscription is closed.")
        offset = self._cursor.offset if isinstance(self._cursor, EventCursor) else self._cursor
        batch = self._read(offset)
        if batch:
            end = offset + len(batch)
            self._cursor = self._cursor_at(end) if self._cursor_at else end
        return tuple(e for e in batch if self._project_id is None or e.after.project_id == self._project_id)

    def close(self):
        self._read = None
        self._cursor_at = None
