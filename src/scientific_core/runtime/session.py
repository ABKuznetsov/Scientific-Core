"""Experimental single-host service for versioned application checkpoints."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3

from ..identity.keys import _check_identifier
from ..sdk import Application


class SessionConflict(ValueError):
    """The expected generation is stale or a write ID was reused."""


@dataclass(frozen=True)
class SessionSnapshot:
    generation: int
    checkpoint: bytes


class SessionStore:
    """One authoritative checkpoint per named session; trusted host owns storage."""

    def __init__(self, path, *, resolver=None):
        self.path = Path(path).resolve()
        self.resolver = resolver
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS sessions
                          (name TEXT PRIMARY KEY, generation INTEGER NOT NULL, payload BLOB NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS session_writes
                          (name TEXT, write_id TEXT, generation INTEGER, digest TEXT,
                           PRIMARY KEY(name, write_id))""")

    def load(self, name):
        _check_identifier(name, "Session")
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db:
            row = db.execute("SELECT generation,payload FROM sessions WHERE name=?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        return SessionSnapshot(*row)

    def publish(self, name, write_id, expected, checkpoint):
        _check_identifier(name, "Session")
        _check_identifier(write_id, "Write ID")
        if type(expected) is not int or expected < 0 or type(checkpoint) is not bytes:
            raise ValueError("Expected a nonnegative generation and immutable checkpoint bytes.")
        digest = sha256(checkpoint).hexdigest()
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            receipt = db.execute("SELECT generation,digest FROM session_writes WHERE name=? AND write_id=?",
                                 (name, write_id)).fetchone()
            if receipt is not None:
                if receipt != (expected + 1, digest):
                    raise SessionConflict("Write ID already belongs to a different update.")
                return receipt[0]
            current = db.execute("SELECT generation FROM sessions WHERE name=?", (name,)).fetchone()
            if expected != (current[0] if current else 0):
                raise SessionConflict("Session generation changed.")
            Application.from_checkpoint(checkpoint, resolver=self.resolver)
            generation = expected + 1
            db.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?)", (name, generation, checkpoint))
            db.execute("INSERT INTO session_writes VALUES (?,?,?,?)", (name, write_id, generation, digest))
            return generation
