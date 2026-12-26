"""Bounded local access decisions. No arguments, grant capabilities or exception text."""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3
from threading import RLock
from time import time_ns


@dataclass(frozen=True, slots=True)
class Decision:
    sequence: int
    timestamp_ns: int
    event: str
    grant_id: str | None
    command_key: str | None


def _key(command_id):
    return sha256(command_id.encode("utf-8")).hexdigest() if command_id is not None else None


class AccessAudit:
    """Optional independent history. A decision is not a durable project receipt."""

    def __init__(self, path=None, *, limit=1024):
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive history limit.")
        self._lock = RLock()
        self._rows = deque(maxlen=limit)
        self._next = 1
        self._path = None if path is None else Path(path).resolve()
        self.storage_errors = 0
        if self._path is not None:
            db = sqlite3.connect(self._path)
            try:
                with db:
                    db.execute("CREATE TABLE IF NOT EXISTS access_decisions ("
                               "sequence INTEGER PRIMARY KEY AUTOINCREMENT, timestamp_ns INTEGER NOT NULL,"
                               "event TEXT NOT NULL, grant_id TEXT, command_key TEXT)")
                    rows = db.execute("SELECT sequence,timestamp_ns,event,grant_id,command_key "
                                      "FROM access_decisions ORDER BY sequence DESC LIMIT ?", (limit,)).fetchall()
                    self._rows.extend(Decision(*row) for row in reversed(rows))
                    if rows:
                        self._next = rows[0][0] + 1
            finally:
                db.close()

    def _record(self, event, grant_id=None, command_id=None):
        with self._lock:
            data = (time_ns(), event, grant_id, _key(command_id))
            sequence = self._next
            if self._path is not None:
                try:
                    db = sqlite3.connect(self._path, timeout=0.25)
                    try:
                        with db:
                            sequence = db.execute("INSERT INTO access_decisions "
                                                  "(timestamp_ns,event,grant_id,command_key) VALUES (?,?,?,?)",
                                                  data).lastrowid
                            db.execute("DELETE FROM access_decisions WHERE sequence <= ?",
                                       (sequence - self._rows.maxlen,))
                    finally:
                        db.close()
                except sqlite3.Error:
                    # An optional diagnostic failure must never undo a revocation or receipt.
                    self.storage_errors += 1
            self._next = sequence + 1
            self._rows.append(Decision(sequence, *data))

    def events(self, *, grant_id=None, command_id=None):
        """Filter this owner's bounded history by a decision ID or a known command."""
        key = _key(command_id)
        with self._lock:
            return tuple(row for row in self._rows if (grant_id is None or row.grant_id == grant_id)
                         and (key is None or row.command_key == key))
