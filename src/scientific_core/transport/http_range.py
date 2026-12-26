"""Experimental, restartable download of a known DataRef over HTTP byte ranges."""
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPSConnection, IncompleteRead
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit

from . import DataRef, FileResolver
from .disk import _checkpoint, _task_io
from .limits import TransferBudget, TransferLimitExceeded
from .memory import _hold_payload


@dataclass(frozen=True, slots=True)
class StagingUsage:
    objects: int
    chunks: int
    payload_bytes: int
    file_bytes: int


def staging_usage(staging):
    """Report retained prefixes separately from the size of the SQLite file."""
    path = Path(staging)
    if not path.exists():
        return StagingUsage(0, 0, 0, 0)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        objects, chunks, payload = db.execute("""
            SELECT count(*), coalesce(sum(n),0), coalesce(sum(total),0)
            FROM (SELECT count(*) n, sum(length(data)) total FROM chunks GROUP BY digest,size)
        """).fetchone()
    return StagingUsage(objects, chunks, payload, path.stat().st_size)


class _Chunks:
    def __init__(self, rows, check):
        self.rows = iter(rows)
        self.check = check
        self.offset = 0

    def read(self, size):
        self.check()
        row = next(self.rows, None)
        if row is None:
            return b""
        offset, data = row
        if offset != self.offset or type(data) is not bytes or not data:
            raise ValueError("Invalid staged range sequence.")
        self.offset += len(data)
        return data


def _offset(db, key):
    row = db.execute("""SELECT offset, length(data) FROM chunks WHERE digest=? AND size=?
                        ORDER BY offset DESC LIMIT 1""", key).fetchone()
    if row is None:
        return 0
    offset, length = row
    if type(offset) is not int or offset < 0 or not length:
        return None
    return offset + length


def _remove(db, key):
    db.execute("DELETE FROM chunks WHERE digest=? AND size=?", key)


def _cached(destination, ref, check):
    check()
    try:
        destination.verify(ref)
    except FileNotFoundError:
        return False
    check()
    return True


def _receive(endpoint, ref, start, end, timeout, policy, budget):
    connection = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    target = endpoint.path or "/"
    if endpoint.query:
        target += "?" + endpoint.query
    with closing(connection(endpoint.hostname, endpoint.port, timeout=timeout)) as client:
        if policy is not None:
            policy._bind_connection(client)
        if budget is not None:
            budget._record(requests=1)
        client.request("GET", target, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        with client.getresponse() as reply:
            if reply.status != 206 or reply.getheader("Content-Range") != f"bytes {start}-{end}/{ref.size}":
                raise ValueError("Source did not return the requested byte range.")
            length = end - start + 1
            try:
                data = reply.read(length + 1)
            except IncompleteRead as error:
                if budget is not None:
                    budget._record(received=len(error.partial))
                raise
            if budget is not None:
                budget._record(received=len(data))
            if len(data) != length:
                raise ConnectionError("Range response has an unexpected length.")
            return data


def fetch(url: str, ref: DataRef, destination: FileResolver, staging, *,
          chunk_size=1024 * 1024, timeout=30, policy=None, budget=None, _guard=nullcontext):
    """Resume an exact Range download. The optional budget is shared across callers."""
    if type(ref) is not DataRef or type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("Expected a DataRef and a positive chunk size.")
    if budget is not None and not isinstance(budget, TransferBudget):
        raise TypeError("Expected TransferBudget.")
    if policy is not None:
        policy.require(url)
        if ref.size > policy.max_download_bytes:
            raise ValueError("Object exceeds the download budget.")
    endpoint = urlsplit(url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None or endpoint.fragment:
        raise ValueError("Expected an HTTP(S) URL without credentials or fragment.")

    def check():
        _checkpoint()
        with _guard():
            pass

    @contextmanager
    def publish():
        with _guard():
            _checkpoint()
            yield

    if _cached(destination, ref, check):
        return ref
    io = _task_io.get()
    if io is not None:
        if budget is not None and budget is not io.host.transfers:
            raise ValueError("Transfer uses a different managed budget.")
        if io.transfers is None:
            raise TransferLimitExceeded("active")
        budget = io.transfers
    reservation = nullcontext() if budget is None else budget._reserve(ref, check)
    with reservation:
        # A concurrent owner may have completed the same object while we waited.
        if budget is not None and _cached(destination, ref, check):
            return ref
        key = (ref.fingerprint.sha256, str(ref.size))
        disk = budget.disk_budget if budget is not None else None
        with closing(sqlite3.connect(Path(staging))) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS chunks
                          (digest TEXT, size TEXT, offset INTEGER, data BLOB NOT NULL,
                           PRIMARY KEY(digest,size,offset))""")
            while True:
                check()
                offset = _offset(db, key)
                if offset is not None and offset < ref.size:
                    # No SQLite transaction or grant lock is held during network I/O.
                    end = min(offset + chunk_size, ref.size) - 1
                    if not offset and budget is None and _cached(destination, ref, check):
                        return ref
                    check()
                    space = nullcontext() if io is None else _hold_payload(io.host.memory, end - offset + 2)
                    with space:
                        data = _receive(endpoint, ref, offset, end, timeout, policy, budget)
                        check()
                        with db:
                            db.execute("BEGIN IMMEDIATE")
                            check()
                            if _offset(db, key) == offset:
                                if offset == 0 and _cached(destination, ref, check):
                                    return ref
                                db.execute("INSERT INTO chunks VALUES (?,?,?,?)", (*key, offset, data))
                        del data
                    continue

                with db:
                    db.execute("BEGIN IMMEDIATE")
                    check()
                    if _cached(destination, ref, check):
                        _remove(db, key)
                        return ref
                    if _offset(db, key) != offset:
                        continue
                    try:
                        if offset != ref.size:
                            raise ValueError("Staged content exceeds declared length.")
                        copy_reservation = disk._reserve(ref.size) if disk is not None else nullcontext()
                        space = nullcontext()
                        if io is not None:
                            peak, = db.execute("SELECT max(length(data)) FROM chunks WHERE digest=? AND size=?",
                                               key).fetchone()
                            space = _hold_payload(io.host.memory, peak or 0)
                        with copy_reservation, space:
                            rows = db.execute("SELECT offset,data FROM chunks WHERE digest=? AND size=? ORDER BY offset", key)
                            destination._put(_Chunks(rows, check), ref, publish)
                    except ValueError:
                        # Discard a poisoned prefix so an explicit retry can recover.
                        _remove(db, key)
                        db.commit()
                        raise
                    _remove(db, key)
                    return ref
