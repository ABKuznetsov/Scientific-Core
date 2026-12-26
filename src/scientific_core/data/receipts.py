"""Durable evidence bound to one source and an exact typed write."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import math
import re
import struct
from typing import Protocol

from ..identity.keys import _check_identifier


class DataAccessError(RuntimeError):
    """Provider operation failed or a previous operation invalidated this transaction."""


class CommitUnknown(DataAccessError):
    """The client must reconcile this operation on a fresh connection."""
    def __init__(self, source_id, operation_id):
        self.source_id = source_id
        self.operation_id = operation_id
        super().__init__("Write acknowledgement lost. Check the operation receipt before retrying.")


class ReceiptUnavailable(DataAccessError):
    """The provider cannot prove the identity or version of its receipt store."""


class ReceiptConflict(DataAccessError):
    """An operation key already belongs to a different request."""


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    source_id: str
    operation_id: str
    name: str
    digest: str
    rows: int

    def __post_init__(self):
        for value in (self.source_id, self.operation_id, self.name):
            _check_identifier(value, "Receipt identifier")
        if (type(self.digest) is not str or not re.fullmatch("[0-9a-f]{64}", self.digest)
                or type(self.rows) is not int or self.rows < 0):
            raise ReceiptUnavailable("Malformed write receipt.")


@dataclass(frozen=True, slots=True)
class WriteResult:
    receipt: WriteReceipt
    replayed: bool


class ReceiptConnection(Protocol):
    """Optional extension of DataConnection. All methods use the active transaction."""
    def receipt(self, source_id: str, operation_id: str) -> WriteReceipt | None: ...
    def record_receipt(self, receipt: WriteReceipt) -> None: ...
    def write_profile(self, name: str, generation: str | None) -> bytes: ...


def _feed(digest, values):
    digest.update(struct.pack(">Q", len(values)))
    for value in values:
        if value is None:
            digest.update(b"n")
        elif type(value) is int:
            digest.update(b"i" + struct.pack(">q", value))
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError("Non-finite values cannot identify portable writes.")
            digest.update(b"f" + struct.pack(">d", value))
        elif type(value) in (str, bytes):
            data = value.encode("utf-8") if type(value) is str else value
            digest.update((b"s" if type(value) is str else b"b") + struct.pack(">Q", len(data)))
            digest.update(data)
        else:
            raise TypeError("Unsupported write value.")


def _fingerprint(descriptor, source_id, operation_id, name, profile, generation):
    if type(profile) is not bytes:
        raise ReceiptUnavailable("Missing immutable operation profile.")
    digest = sha256(b"scientific-core.write.v1")
    _feed(digest, (source_id, operation_id, name, descriptor.snapshot().payload, profile))
    _feed(digest, () if generation is None else generation)
    return digest


_IDENTITY = """CREATE TABLE sc_write_store (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), version INTEGER NOT NULL,
    source_id TEXT NOT NULL)"""
_RECEIPTS = """CREATE TABLE sc_write_receipts (
    operation_id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL,
    digest TEXT NOT NULL, rows INTEGER NOT NULL CHECK(rows>=0))"""


def _sqlite_store(db, source_id, *, create=False):
    """Refuse partial or foreign layouts. Never create a store on a read or retry."""
    _check_identifier(source_id, "Source ID")
    schema = dict(db.execute("""SELECT name,sql FROM main.sqlite_master
                              WHERE name COLLATE NOCASE IN ('sc_write_store','sc_write_receipts')"""))
    if create and not schema:
        db.execute(_IDENTITY)
        db.execute(_RECEIPTS)
        db.execute("INSERT INTO main.sc_write_store VALUES(1,1,?)", (source_id,))
        return
    if schema != {"sc_write_store": _IDENTITY, "sc_write_receipts": _RECEIPTS}:
        raise ReceiptUnavailable("Receipt store is absent or incompatible.")
    if db.execute("SELECT * FROM main.sc_write_store").fetchall() != [(1, 1, source_id)]:
        raise ReceiptUnavailable("Unexpected receipt store identity or version.")


class _SQLiteReceipts:
    def receipt(self, source_id, operation_id):
        _sqlite_store(self.db, source_id)
        with closing(self.db.execute(
                "SELECT name,digest,rows FROM main.sc_write_receipts WHERE operation_id=?",
                (operation_id,))) as cursor:
            row = cursor.fetchone()
        return None if row is None else WriteReceipt(source_id, operation_id, *row)

    def record_receipt(self, receipt):
        if not self.db.in_transaction:
            raise ReceiptUnavailable("Write escaped the active SQLite transaction.")
        self.db.execute("INSERT INTO main.sc_write_receipts VALUES(?,?,?,?)",
                        (receipt.operation_id, receipt.name, receipt.digest, receipt.rows))

    def write_profile(self, name, generation):
        digest = sha256()
        _feed(digest, (self.writes[name], None if generation is None else self.reads[generation]))
        return digest.digest()
