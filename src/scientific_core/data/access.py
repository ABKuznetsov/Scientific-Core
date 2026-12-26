"""Trusted named operations. The application owns the schema, statement set and grants."""
from concurrent.futures import CancelledError
from contextlib import contextmanager, closing, ExitStack
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Protocol, Iterator

from ..contracts.families import FamilyRef, ExtensionDescriptor
from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..runtime.diagnostics import _phase, _counters
from ..transport.memory import MemoryBudget, _hold_payload
from .arrays import _checkpoint
from .receipts import (CommitUnknown, DataAccessError, ReceiptConflict, ReceiptUnavailable,
                       WriteReceipt, WriteResult, _SQLiteReceipts, _sqlite_store, _feed, _fingerprint)


DATA_ACCESS = FamilyRef("core.data-access", 1)


class GenerationConflict(DataAccessError):
    """A continuation belongs to another committed source generation."""


class DataConnection(Protocol):
    def rows(self, name: str, parameters: tuple) -> Iterator[tuple]: ...
    def write(self, name: str, parameters: tuple) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


class DataProvider(Protocol):
    def connect(self, *, write: bool) -> DataConnection: ...


def _conforms(descriptor, provider):
    return "read" in descriptor.capabilities and callable(getattr(provider, "connect", None))


def _size(values):
    if type(values) is not tuple:
        raise TypeError("Use a tuple of scalar fields.")
    size = 0
    for value in values:
        if type(value) is str:
            size += len(value.encode("utf-8"))
        elif type(value) is bytes:
            size += len(value)
        elif value is None:
            size += 1
        elif type(value) is float or type(value) is int and -(2**63) <= value < 2**63:
            size += 8
        else:
            raise TypeError("Unsupported scalar field.")
    return size


class SQLiteProvider:
    """Open one existing local database per transaction. Only the host supplies SQL."""

    def __init__(self, path, *, reads, writes=None, max_value_bytes=8 * 1024**2, lock_timeout=5.0):
        self._uri = Path(path).resolve().as_uri()
        self._reads, self._writes = dict(reads), dict(writes or {})
        for table in (self._reads, self._writes):
            for name, sql in table.items():
                _check_identifier(name, "Statement name")
                if type(sql) is not str or not sql.strip():
                    raise ValueError("Expected host-defined SQL.")
        if type(max_value_bytes) is not int or not 1 <= max_value_bytes <= 2**31 - 1:
            raise ValueError("Invalid SQLite value limit.")
        self._limit = max_value_bytes
        if type(lock_timeout) not in (int, float) or not isfinite(lock_timeout) or not 0 <= lock_timeout <= 2**31/1000:
            raise ValueError("Invalid SQLite lock timeout.")
        self._lock_timeout = lock_timeout

    def prepare_receipts(self, source_id):
        """Explicitly provision or validate the receipt tables of an existing database."""
        with _translate(), closing(sqlite3.connect(self._uri + "?mode=rw", uri=True,
                                                   isolation_level=None, timeout=self._lock_timeout)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _sqlite_store(db, source_id, create=True)

    def connect(self, *, write):
        mode = "rw" if write else "ro"
        db = sqlite3.connect(f"{self._uri}?mode={mode}", uri=True, isolation_level=None,
                             timeout=self._lock_timeout)
        try:
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, self._limit)
            db.execute("PRAGMA foreign_keys=ON")
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            return _SQLiteConnection(db, self._reads, self._writes if write else {})
        except BaseException:
            db.close()
            raise


class _SQLiteConnection(_SQLiteReceipts):
    def __init__(self, db, reads, writes):
        self.db = db
        self.reads, self.writes = reads, writes
        self._interrupted = None
        self._active_queries = 0

    def _progress(self):
        try:
            _checkpoint()
        except (CancelledError, TimeoutError) as error:
            self._interrupted = error
            return 1
        return 0

    @contextmanager
    def _interruptible(self):
        # A query may compute for a long time before producing its first row.
        from ..runtime.context import _active
        if _active.get() is None:
            yield
            return
        if not self._active_queries:
            self.db.set_progress_handler(self._progress, 1000)
        self._active_queries += 1
        try:
            yield
        except sqlite3.Error:
            if self._interrupted is not None:
                raise self._interrupted from None
            raise
        finally:
            self._active_queries -= 1
            if not self._active_queries:
                self.db.set_progress_handler(None, 0)
                self._interrupted = None

    def rows(self, name, parameters):
        with self._interruptible(), closing(self.db.execute(self.reads[name], parameters)) as cursor:
            yield from cursor

    def write(self, name, parameters):
        with self._interruptible(), closing(self.db.execute(self.writes[name], parameters)) as cursor:
            if cursor.description is not None:
                raise ValueError("A write operation cannot return rows.")

    def commit(self):
        self.db.commit()

    def rollback(self):
        self.db.rollback()

    def close(self):
        self.db.close()


@contextmanager
def _translate():
    try:
        yield
    except sqlite3.Error:
        raise DataAccessError("SQLite operation failed.") from None


class DataTransaction:
    """Single owner. An operation failure poisons the entire transaction."""

    def __init__(self, source, connection, write):
        self._source, self._connection, self._write = source, connection, write
        self._failed = self._closed = False
        self._streams = set()
        self._writes = set()
        self._commit_started = False

    def generation(self, name, *, expected=None):
        """Read a host-maintained version from the same transactional snapshot."""
        with self._operation():
            if "snapshot" not in self._source._descriptor.capabilities:
                raise ValueError("Provider does not advertise consistent snapshots.")
            with closing(self.batches(name, batch_rows=1, row_bytes=128)) as pages:
                page = next(pages, ())
                if not page or len(page[0]) != 1 or next(pages, None) is not None:
                    raise ValueError("Expected one generation value.")
                value = page[0][0]
            if type(value) not in (str, bytes, int):
                raise ValueError("Expected a text, bytes or integer generation.")
            if expected is not None and (type(value) is not type(expected) or value != expected):
                raise GenerationConflict("Source generation changed.")
            return value

    def _check(self):
        if self._closed:
            raise ScopeClosed("Transaction is closed.")
        if self._failed:
            raise DataAccessError("Transaction requires rollback.")
        _checkpoint()
        self._source._check()

    def _require(self, name, mode, *, lookup=False):
        self._check()
        _check_identifier(name, "Operation name")
        if mode == "write" and not self._write and not lookup:
            raise PermissionError("Read-only transaction.")
        if self._source._authorize(name, mode) is not True:
            raise PermissionError("Data access denied.")
        self._check()

    @contextmanager
    def _operation(self):
        try:
            with _translate():
                yield
        except GeneratorExit:
            raise
        except BaseException:
            self._failed = True
            raise

    def batches(self, name, parameters=(), *, batch_rows=128, row_bytes=4096):
        """Iterate immutable pages under a declared maximum scalar payload per row."""
        with self._operation():
            self._require(name, "read")
            _size(parameters)
            if type(batch_rows) is not int or batch_rows < 1 or type(row_bytes) is not int or row_bytes < 1:
                raise ValueError("Expected positive batch and row limits.")

        def pages():
            try:
                # Arm cleanup even if the caller closes before reading the first page.
                yield
                with self._operation():
                    self._require(name, "read")
                    with _hold_payload(self._source._budget, batch_rows * row_bytes):
                        rows = iter(self._connection.rows(name, parameters))
                        try:
                            while True:
                                with _phase("query_batch"):
                                    self._require(name, "read")
                                    page = []
                                    for row in rows:
                                        _checkpoint()
                                        if _size(row) > row_bytes:
                                            raise MemoryError("Provider exceeded the declared row limit.")
                                        page.append(row)
                                        if len(page) == batch_rows:
                                            break
                                    self._require(name, "read")
                                    if not page:
                                        break
                                    if (metrics := _counters()) is not None:
                                        metrics.query_rows += len(page)
                                yield tuple(page)
                                if len(page) < batch_rows:
                                    break
                                del page
                        finally:
                            close = getattr(rows, "close", None)
                            if close is not None:
                                close()
            finally:
                self._streams.discard(iterator)

        iterator = pages()
        next(iterator)
        self._streams.add(iterator)
        return iterator

    def write(self, name, records):
        """Bind each tuple separately, committing only on successful context exit."""
        with self._operation(), _phase("query_write"):
            self._require(name, "write")
            self._writes.add(name)
            count = 0
            for values in records:
                self._require(name, "write")
                _size(values)
                self._connection.write(name, values)
                count += 1
            if (metrics := _counters()) is not None:
                metrics.query_rows += count
            return count

    def _finish(self, commit):
        if self._closed:
            if commit:
                raise ScopeClosed("Transaction was closed before commit.")
            return
        try:
            with _translate():
                with ExitStack() as cleanup:
                    for iterator in self._streams:
                        cleanup.callback(iterator.close)
                self._streams.clear()
                if commit:
                    self._check()
                    for name in sorted(self._writes):
                        self._require(name, "write")
                    self._commit_started = True
                    self._connection.commit()
                    return
        except BaseException:
            self._connection.rollback()
            raise
        else:
            self._connection.rollback()
        finally:
            self._closed = True
            self._source._transactions.discard(self)
            self._connection.close()


class DataSource:
    """Session-owned access to one exact family registration and authorization policy."""

    def __init__(self, registry, descriptor, provider, authorize, memory_budget, *, source_id=None):
        if type(descriptor) is not ExtensionDescriptor or descriptor.family != DATA_ACCESS:
            raise ValueError("Expected a versioned data access descriptor.")
        if not callable(authorize):
            raise TypeError("An explicit authorization policy is required.")
        if memory_budget is not None and not isinstance(memory_budget, MemoryBudget):
            raise TypeError("Expected MemoryBudget.")
        if source_id is not None:
            _check_identifier(source_id, "Source ID")
        self._source_id = source_id
        registry.register_family(DATA_ACCESS, _conforms)
        if provider is not None:
            registry.register(descriptor, provider)
        self._provider = registry.resolve(descriptor)
        self._registry, self._descriptor = registry, descriptor
        self._authorize, self._budget = authorize, memory_budget
        self._transactions = set()
        self._closed = False

    def _key(self, operation_id, name):
        self._check()
        _check_identifier(name, "Operation name")
        _check_identifier(operation_id, "Operation ID")
        if self._source_id is None or not {"write", "receipts"}.issubset(self._descriptor.capabilities):
            raise ReceiptUnavailable("A source identity and a receipt-capable writer are required.")

    def _lookup(self, tx, operation_id, name):
        tx._require(name, "write", lookup=True)
        connection = tx._connection
        if not all(callable(getattr(connection, method, None))
                   for method in ("receipt", "record_receipt", "write_profile")):
            raise ReceiptUnavailable("Missing receipt provider operations.")
        with _translate():
            saved = connection.receipt(self._source_id, operation_id)
        tx._require(name, "write", lookup=True)
        if saved is not None:
            if (type(saved) is not WriteReceipt or saved.source_id != self._source_id
                    or saved.operation_id != operation_id):
                raise ReceiptUnavailable("Unexpected receipt identity.")
            if saved.name != name:
                raise ReceiptConflict("Key belongs to another operation.")
        return saved

    def receipt(self, operation_id, name):
        """Check committed evidence on a fresh connection under the current write grant."""
        self._key(operation_id, name)
        with _phase("source_lookup"), self.transaction() as tx:
            return self._lookup(tx, operation_id, name)

    def write_once(self, operation_id, name, records, *, generation=None):
        """Commit a typed batch and its receipt together, or verify an exact retry."""
        self._key(operation_id, name)
        if generation is not None:
            if (type(generation) is not tuple or len(generation) != 2 or
                    type(generation[1]) not in (int, str, bytes) or _size((generation[1],)) > 128):
                raise ValueError("Expected a query name and one generation value.")
            _check_identifier(generation[0], "Generation query")
        tx = None
        with _phase("source_write"):
            metrics = _counters()
            try:
                with self.transaction(write=True) as tx, _translate():
                    saved = self._lookup(tx, operation_id, name)
                    if generation is not None:
                        tx._require(generation[0], "read")
                        if saved is None:
                            tx.generation(generation[0], expected=generation[1])
                    connection = tx._connection
                    profile = connection.write_profile(name, generation[0] if generation else None)
                    digest = _fingerprint(self._descriptor, self._source_id, operation_id, name,
                                          profile, generation)
                    count = 0
                    tx._writes.add(name)
                    for row in records:
                        tx._require(name, "write")
                        with _hold_payload(self._budget, _size(row)):
                            _feed(digest, row)
                            if saved is None:
                                connection.write(name, row)
                        count += 1
                    receipt = WriteReceipt(self._source_id, operation_id, name, digest.hexdigest(), count)
                    if generation is not None:
                        tx._require(generation[0], "read")
                    tx._require(name, "write")
                    if saved is None:
                        connection.record_receipt(receipt)
                    elif saved != receipt:
                        raise ReceiptConflict("Key belongs to another write batch.")
            except Exception:
                if tx is not None and tx._commit_started:
                    if metrics is not None:
                        metrics.commit_unknown += 1
                    raise CommitUnknown(self._source_id, operation_id) from None
                raise
            if metrics is not None:
                metrics.receipt_replays += int(saved is not None)
                metrics.query_rows += count if saved is None else 0
            return WriteResult(receipt, saved is not None)

    def _check(self):
        if self._closed:
            raise ScopeClosed("Data source is closed.")
        if self._registry.resolve(self._descriptor) is not self._provider:
            raise PermissionError("Provider registration changed.")

    @contextmanager
    def transaction(self, *, write=False):
        self._check()
        if type(write) is not bool:
            raise TypeError("Expected a boolean write flag.")
        if write and "write" not in self._descriptor.capabilities:
            raise PermissionError("Provider has no write capability.")
        _checkpoint()
        with _translate():
            connection = self._provider.connect(write=write)
        tx = DataTransaction(self, connection, write)
        self._transactions.add(tx)
        try:
            yield tx
        except BaseException:
            tx._finish(False)
            raise
        else:
            tx._finish(True)

    def close(self):
        self._closed = True
        errors = []
        for tx in tuple(self._transactions):
            try:
                tx._finish(False)
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Database cleanup failed.", errors)
