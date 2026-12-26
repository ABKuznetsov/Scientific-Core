"""Experimental byte-cache policies and a disposable SQLite content cache."""
from contextlib import closing
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from pathlib import Path
import sqlite3

from . import DataRef


class CachePolicy(Enum):
    REUSE = "reuse"
    SEQUENTIAL = "sequential"
    BYPASS = "bypass"
    CACHE_ONLY = "cache-only"


class CacheMiss(KeyError):
    """The requested verified bytes are absent from this cache."""


@dataclass(frozen=True, slots=True)
class CacheMetrics:
    hits: int
    misses: int
    bypasses: int
    evictions: int
    resident_bytes: int


class DiskContentCache:
    """One dedicated DB per trust scope. The quota counts retained payload bytes."""

    def __init__(self, path, *, max_bytes):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Expected a nonnegative byte budget.")
        self._path = Path(path)
        self._max_bytes = max_bytes
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS cache_entries (digest TEXT PRIMARY KEY, data BLOB NOT NULL)")
            self._trim(db)

    def _trim(self, db):
        size, = db.execute("SELECT COALESCE(SUM(length(data)), 0) FROM cache_entries").fetchone()
        while size > self._max_bytes:
            row, length = db.execute("SELECT rowid, length(data) FROM cache_entries ORDER BY rowid LIMIT 1").fetchone()
            db.execute("DELETE FROM cache_entries WHERE rowid=?", (row,))
            size -= length

    def put(self, ref, data):
        if type(ref) is not DataRef or type(data) is not bytes:
            raise TypeError("Expected a DataRef and immutable bytes.")
        if len(data) != ref.size or sha256(data).hexdigest() != ref.fingerprint.sha256:
            raise ValueError("Content differs from expected DataRef.")
        if ref.size > self._max_bytes or self._max_bytes == 0:
            return False
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("INSERT OR REPLACE INTO cache_entries VALUES (?,?)", (ref.fingerprint.sha256, data))
            self._trim(db)
        return True

    def get(self, ref):
        if type(ref) is not DataRef:
            raise TypeError("Expected DataRef.")
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT length(data) FROM cache_entries WHERE digest=?", (ref.fingerprint.sha256,)).fetchone()
            if row is None:
                raise CacheMiss(ref)
            if row[0] != ref.size or ref.size > self._max_bytes:
                raise ValueError("Cached length differs from expected size or exceeds budget.")
            data, = db.execute("SELECT data FROM cache_entries WHERE digest=?", (ref.fingerprint.sha256,)).fetchone()
            if sha256(data).hexdigest() != ref.fingerprint.sha256:
                raise ValueError("Corrupt cached content.")
            db.execute("UPDATE cache_entries SET rowid=(SELECT MAX(rowid)+1 FROM cache_entries) WHERE digest=?",
                       (ref.fingerprint.sha256,))
            return data

    def clear(self):
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute("DELETE FROM cache_entries")
