"""Rebuildable local metadata for one project selection, namespace and schema."""

from bisect import bisect_left, insort_left
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import hashlib
import hmac
import json
from math import isfinite
import operator
from pathlib import Path
import secrets
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock

from ..identity import NamespaceId, ObjectId, ProjectRevision, RevisionId, RevisionRef, SchemaRef
from ..identity.keys import _check_identifier
from ..project import ProjectConflict
from ..runtime.context import _active
from ..runtime.diagnostics import _phase, _counters


_TYPES = {int: "INTEGER", float: "REAL", str: "TEXT", bool: "INTEGER"}
_OPERATORS = {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}


class IndexUnavailable(RuntimeError):
    """The host needs to rebuild the index or open a new one."""


class InvalidCursor(ValueError):
    """Continuation does not belong to this query, index generation or grant."""


@dataclass(frozen=True, slots=True)
class MetadataQuery:
    columns: tuple[str, ...]
    where: tuple[tuple[str, str, object], ...] = ()
    order_by: str | None = None
    descending: bool = False
    limit: int = 50
    summarize: str | None = None


@dataclass(frozen=True, slots=True)
class MetadataRow:
    ref: RevisionRef
    values: tuple


@dataclass(frozen=True, slots=True)
class MetadataSummary:
    count: int
    minimum: int | float | None
    maximum: int | float | None
    average: float | None


@dataclass(frozen=True, slots=True)
class MetadataPage:
    revision: ProjectRevision
    columns: tuple[str, ...]
    rows: tuple[MetadataRow, ...]
    next_cursor: str | None
    summary: MetadataSummary | None
    provider: str = field(default="sqlite", compare=False)
    _origin: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class MetadataUpdate:
    revision: ProjectRevision
    examined: int
    removed: int
    written: int
    row_count: int


def _checkpoint():
    context = _active.get()
    if context is not None:
        context.checkpoint()


class _Average:
    """Sum exact binary ratios so both traversal orders round the same total."""

    def __init__(self):
        self.total = self.count = 0
        self.scale = 1

    def step(self, value):
        numerator, denominator = value.as_integer_ratio()
        # All denominators are powers of two.
        if denominator > self.scale:
            self.total *= denominator // self.scale
            self.scale = denominator
        self.total += numerator * (self.scale // denominator)
        self.count += 1

    def finalize(self):
        try:
            return self.total / (self.scale * self.count) if self.count else None
        except OverflowError:
            return None


class _Memory:
    """Independent Python filter and sort, retaining only the most recent result order."""

    def __init__(self, fields, records):
        self.positions = {name: i for i, name in enumerate(fields, 2)}
        self.rows = {record[0]: record for record in records}
        self.cached = None

    def verify(self, fields):
        for obj, record in self.rows.items():
            if obj != record[0] or len(record) != len(fields) + 2:
                raise IndexUnavailable("Invalid in-memory metadata row.")
            for kind, value in zip(fields.values(), record[2:]):
                _value(kind, value)

    def _order(self, query):
        if query.order_by is None:
            return operator.itemgetter(0, 1)
        return operator.itemgetter(self.positions[query.order_by], 0, 1)

    def _filter(self, query, records):
        tests = [(self.positions[name], getattr(operator, op), value)
                 for name, op, value in query.where]
        for i, row in enumerate(records):
            if i % 1024 == 0:
                _checkpoint()
            for column, compare, value in tests:
                if not compare(row[column], value):
                    break
            else:
                yield row

    def _summary(self, name, matches):
        pos = self.positions[name]
        average = _Average()
        low = high = None
        for i, row in enumerate(matches):
            if i % 1024 == 0:
                _checkpoint()
            value = row[pos]
            average.step(value)
            if low is None or value < low:
                low = value
            if high is None or value > high:
                high = value
        return MetadataSummary(len(matches), low, high, average.finalize())

    def _replace_match(self, previous, records):
        """Maintain the last ordered selection for a single edit without rescanning all rows."""
        if self.cached is None:
            return None
        query, matches, _ = self.cached
        key = self._order(query)
        updated = matches.copy()
        if previous is not None:
            pos = bisect_left(updated, key(previous), key=key)
            if pos < len(updated) and updated[pos] == previous:
                updated.pop(pos)
        for row in self._filter(query, records):
            insort_left(updated, row, key=key)
        return query, updated, None

    def update(self, affected, records, check):
        if len(affected) == 1:
            obj = affected[0]
            previous = self.rows.get(obj)
            cached = self._replace_match(previous, records)
            check()
            if records:
                self.rows[obj] = records[0]
            else:
                self.rows.pop(obj, None)
            self.cached = cached
            return int(previous is not None)
        rows = self.rows.copy()
        removed = sum(rows.pop(obj, None) is not None for obj in affected)
        rows.update((record[0], record) for record in records)
        check()
        self.rows, self.cached = rows, None
        return removed

    def page(self, query, position):
        if self.cached is None or self.cached[0] != query:
            matches = sorted(self._filter(query, self.rows.values()), key=self._order(query))
            self.cached = query, matches, None
        _, matches, summary = self.cached
        if query.summarize is not None and summary is None:
            summary = self._summary(query.summarize, matches)
            self.cached = query, matches, summary
        start = position or 0
        stop = min(start + query.limit + 1, len(matches))
        columns = [self.positions[name] for name in query.columns]
        result = []
        for i in range(start, stop):
            row = matches[-1 - i if query.descending else i]
            result.append((i + 1, row[0], row[1], *(row[c] for c in columns)))
        return result, summary


def _value(kind, value):
    if type(value) is not kind:
        raise ValueError(f"Expected an exact {kind.__name__} value.")
    if kind is int and not -(2**63) <= value < 2**63:
        raise ValueError("Integer outside the signed 64-bit range.")
    if kind is float and not isfinite(value):
        raise ValueError("Expected a finite float.")
    if kind is str:
        value.encode("utf-8")
    return value


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _row_digest(rows, key):
    """Commutative keyed checksum of unique SQLite rows including continuation IDs."""
    digest = 0
    for i, row in enumerate(rows):
        if i % 1024 == 0:
            _checkpoint()
        data = json.dumps(row, separators=(",", ":"), allow_nan=False).encode()
        digest ^= int.from_bytes(hashlib.blake2b(data, digest_size=32, key=key).digest())
    return digest


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _storage():
    try:
        yield
    except (InterruptedError, TimeoutError):
        raise
    except (OSError, sqlite3.Error) as error:
        raise IndexUnavailable("Cannot access metadata index.") from error


def _cursor(key, query, grant, rowid):
    data = (grant, rowid, query.columns, query.where, query.order_by,
            query.descending, query.limit, query.summarize)
    signature = hmac.digest(key, json.dumps(data).encode(), "sha256")
    return f"{rowid:016x}" + signature.hex()


def _resume(key, query, grant, token):
    if type(token) is str and len(token) == 80 and token.isascii():
        try:
            rowid = int(token[:16], 16)
        except ValueError:
            pass
        else:
            if rowid > 0 and hmac.compare_digest(token, _cursor(key, query, grant, rowid)):
                return rowid
    raise InvalidCursor("Invalid metadata continuation.")


class MetadataIndex:
    """Host-owned, disposable SQLite or memory index. Rebuilds publish only complete generations."""

    def __init__(self, app, project_id, schema, fields, *, namespace, directory=None, provider="sqlite",
                 integrity="file"):
        if integrity not in ("file", "rows") or (provider != "sqlite" and integrity != "file"):
            raise ValueError("Row checksums require SQLite.")
        self._rows_key = secrets.token_bytes(32) if integrity == "rows" else None
        self._summary = None
        if type(provider) is not str or provider not in ("sqlite", "memory"):
            raise ValueError("Expected sqlite or memory as the metadata provider.")
        if namespace is not None and type(namespace) is not NamespaceId:
            raise TypeError("Expected a NamespaceId or explicit None.")
        if type(schema) is not SchemaRef:
            raise TypeError("Expected an exact SchemaRef.")
        app.schemas.get(schema)
        app.store.current(project_id)
        self._store = app.store
        self._origin = app._page_origin
        self._manager = app.activation
        self._project = project_id
        self._namespace = namespace
        self._schema = schema
        self._fields = dict(fields)
        if not 1 <= len(self._fields) <= 32:
            raise ValueError("Declare between 1 and 32 fields.")
        for name, kind in self._fields.items():
            _check_identifier(name, "Field")
            if type(kind) is not type or kind not in _TYPES:
                raise ValueError("Unknown metadata field type.")
        # Only generated names and fixed SQL fragments may enter statement text.
        self._names = {name: f"f{i}" for i, name in enumerate(self._fields)}
        self._lock = Lock()
        self._closed = self._building = False
        self._revision = None
        self._extract = None
        self._count = 0
        self._provider = provider
        self._memory = self._root = self._path = None
        if provider == "sqlite":
            with _storage():
                self._root = TemporaryDirectory(dir=directory)
            self._path = Path(self._root.name).absolute() / "metadata.sqlite"

    @property
    def provider(self):
        return self._provider

    @property
    def path(self):
        """Diagnostic SQLite path, or None for the in-memory provider."""
        return self._path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock, _storage():
            if self._building:
                raise IndexUnavailable("Build in progress.")
            self._closed = True
            self._memory = None
            self._summary = None
            self._extract = None
            if self._root is not None:
                self._root.cleanup()

    def _check_project(self, revision):
        if self._store.current(self._project).revision != revision:
            raise ProjectConflict("Project changed. Refresh or rebuild the metadata index.")

    def _check_storage(self):
        if self._closed or self._revision is None or (self.path is not None and _stamp(self.path) != self._stamp):
            raise IndexUnavailable("Missing or changed metadata index.")

    def _check(self):
        self._check_storage()
        self._check_project(self._revision)

    def verify(self):
        """Check the file digest or validate all in-memory records."""
        with self._lock, _storage():
            self._check()
            if self._memory is not None:
                self._memory.verify(self._fields)
            elif self._checksum(self.path) != self._digest:
                self._revision = None
                raise IndexUnavailable("Metadata index checksum mismatch.")
            self._check()

    def _checksum(self, path):
        if self._rows_key is None:
            return _digest(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise IndexUnavailable("Invalid SQLite structures.")
            return _row_digest(db.execute("SELECT rowid, * FROM items"), self._rows_key)

    def _records(self, refs, extract):
        for i, ref in enumerate(refs):
            if i % 256 == 0:
                _checkpoint()
            if ref.object_id.namespace != self._namespace:
                continue
            revision = self._store.revisions.get(ref)
            if revision.snapshot.schema != self._schema:
                continue
            record = extract(revision)
            if record is None:
                continue
            if type(record) is not dict or record.keys() != self._fields.keys():
                raise ValueError("Expected exactly the declared metadata fields.")
            values = tuple(_value(kind, record[name]) for name, kind in self._fields.items())
            yield (ref.object_id.value, ref.revision_id.value, *values)

    def _build(self, path, records):
        fields = [f"{self._names[name]} {_TYPES[kind]} NOT NULL" for name, kind in self._fields.items()]
        placeholders = ",".join("?" for _ in range(len(fields) + 2))
        with closing(sqlite3.connect(path)) as db:
            with db:
                db.execute("CREATE TABLE items(obj TEXT NOT NULL, rev TEXT NOT NULL, "
                           + ", ".join(fields) + ")")
                count = db.executemany(f"INSERT INTO items VALUES ({placeholders})", records).rowcount
                db.execute("CREATE UNIQUE INDEX refs ON items(obj, rev)")
                for column in self._names.values():
                    db.execute(f"CREATE INDEX by_{column} ON items({column}, obj, rev)")
                db.execute("ANALYZE")
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise IndexUnavailable("Invalid metadata index.")
        return count

    @contextmanager
    def _writer(self):
        _checkpoint()
        with self._lock:
            if self._building or self._closed:
                raise IndexUnavailable("Index closed or build already in progress.")
            self._building = True
        try:
            yield self._store.current(self._project)
        finally:
            with self._lock:
                self._building = False

    def rebuild(self, extract):
        """Publish a complete index and retain this extractor for subsequent refreshes."""
        if not callable(extract):
            raise TypeError("Expected a metadata extractor.")
        with self._writer() as state:
            records = self._records(state.refs, extract)
            key = secrets.token_bytes(32)
            if self.provider == "memory":
                memory = _Memory(self._fields, records)
                with self._lock:
                    _checkpoint()
                    self._check_project(state.revision)
                    self._memory = memory
                    self._revision, self._key = state.revision, key
                    self._extract, self._count = extract, len(memory.rows)
                return len(memory.rows)
            with _storage(), TemporaryDirectory(dir=self.path.parent) as stage:
                candidate = Path(stage) / "candidate.sqlite"
                count = self._build(candidate, records)
                digest = self._checksum(candidate)
                with self._lock:
                    _checkpoint()
                    self._check_project(state.revision)
                    candidate.replace(self.path)
                    self._stamp = _stamp(self.path)
                    self._revision, self._key = state.revision, key
                    self._digest = digest
                    self._summary = None
                    self._extract, self._count = extract, count
            return count

    def _sql_update(self, revision, affected, records):
        placeholders = ",".join("?" for _ in range(len(self._fields) + 2))
        digest = self._digest
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db:
            with db:
                def affected_digest():
                    rows = (row for obj in affected for row in
                            db.execute("SELECT rowid, * FROM items WHERE obj=?", (obj,)))
                    return _row_digest(rows, self._rows_key)
                if self._rows_key is not None:
                    digest ^= affected_digest()
                removed = db.executemany("DELETE FROM items WHERE obj=?",
                                         ((obj,) for obj in affected)).rowcount
                db.executemany(f"INSERT INTO items VALUES ({placeholders})", records)
                if self._rows_key is not None:
                    digest ^= affected_digest()
                _checkpoint()
                self._check_project(revision)
        # A committed file must never be exposed with the prior generation's key.
        self._revision = None
        stamp = _stamp(self.path)
        self._digest = _digest(self.path) if self._rows_key is None else digest
        self._summary = None
        if _stamp(self.path) != stamp:
            raise IndexUnavailable("Metadata index changed during verification.")
        self._stamp = stamp
        return removed

    def refresh(self):
        """Advance to the current project selection using the last successful extractor."""
        with self._writer() as state, _storage():
            with self._lock:
                self._check_storage()
                if self._revision == state.revision:
                    self._check_project(state.revision)
                    return MetadataUpdate(state.revision, 0, 0, 0, self._count)
                previous = self._revision
            changed, removed_ids = self._store._selection_delta(previous, state)
            selected = tuple(ref for ref in changed if ref.object_id.namespace == self._namespace)
            affected = [obj.value for obj in removed_ids if obj.namespace == self._namespace]
            affected.extend(ref.object_id.value for ref in selected)
            # Run host code before taking any publication lock or changing a row.
            records = tuple(self._records(selected, self._extract))
            key = secrets.token_bytes(32)
            with self._lock:
                self._check_storage()
                _checkpoint()
                self._check_project(state.revision)
                removed = 0
                if affected and self._memory is not None:
                    def check():
                        _checkpoint()
                        self._check_project(state.revision)

                    removed = self._memory.update(affected, records, check)
                elif affected:
                    removed = self._sql_update(state.revision, affected, records)
                self._count += len(records) - removed
                self._revision, self._key = state.revision, key
                self._check_project(state.revision)
                return MetadataUpdate(state.revision, len(selected), removed, len(records), self._count)

    def _column(self, name):
        if type(name) is not str or name not in self._names:
            raise ValueError("Unknown metadata field.")
        return self._names[name]

    def _validate(self, query):
        if (type(query) is not MetadataQuery or type(query.columns) is not tuple
                or not 1 <= len(query.columns) <= len(self._fields)
                or type(query.where) is not tuple or len(query.where) > 32
                or type(query.limit) is not int or not 1 <= query.limit <= 1000
                or type(query.descending) is not bool):
            raise ValueError("Invalid metadata query, projection or page size.")
        columns = tuple(self._column(name) for name in query.columns)
        if len(set(columns)) != len(columns):
            raise ValueError("Repeated metadata column.")
        if query.order_by is not None:
            self._column(query.order_by)
        if query.summarize is not None:
            self._column(query.summarize)
            if self._fields[query.summarize] not in (int, float):
                raise ValueError("Summary requires a numeric field.")
        for term in query.where:
            if type(term) is not tuple or len(term) != 3:
                raise ValueError("Expected a field, operator and value.")
            name, op, value = term
            if type(op) is not str or op not in _OPERATORS:
                raise ValueError("Unsupported comparison.")
            self._column(name)
            _value(self._fields[name], value)

    def _sql_page(self, query, rowid):
        columns = [self._names[name] for name in query.columns]
        order = ["obj", "rev"]
        if query.order_by is not None:
            order.insert(0, self._names[query.order_by])
        terms = [f"{self._names[name]} {_OPERATORS[op]} ?" for name, op, _ in query.where]
        params = [value for _, _, value in query.where]
        uri = self.path.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            summary = None
            key = (query.summarize, query.where)
            metrics = _counters()
            if query.summarize is not None and self._summary is not None and self._summary[0] == key:
                summary = self._summary[1]
                if metrics is not None:
                    metrics.cache_hits += 1
            elif query.summarize is not None:
                db.create_aggregate("stable_average", 1, _Average)
                field = self._names[query.summarize]
                sql = f"SELECT COUNT(*), MIN({field}), MAX({field}), stable_average({field}) FROM items"
                if terms:
                    sql += " WHERE " + " AND ".join(terms)
                summary = MetadataSummary(*db.execute(sql, params).fetchone())
                self._summary = (key, summary)
                if metrics is not None:
                    metrics.cache_misses += 1
                    metrics.aggregated_rows += summary.count
            if rowid is not None:
                keys = ", ".join(order)
                last = db.execute(f"SELECT {keys} FROM items WHERE rowid=?", (rowid,)).fetchone()
                if last is None:
                    raise IndexUnavailable("Missing continuation row.")
                op = "<" if query.descending else ">"
                terms.append(f"({keys}) {op} (" + ", ".join("?" for _ in order) + ")")
                params.extend(last)
            sql = "SELECT rowid, obj, rev, " + ", ".join(columns) + " FROM items"
            if terms:
                sql += " WHERE " + " AND ".join(terms)
            direction = " DESC" if query.descending else " ASC"
            sql += " ORDER BY " + ", ".join(key + direction for key in order) + " LIMIT ?"
            result = db.execute(sql, (*params, query.limit + 1)).fetchall()
        return result, summary

    def page(self, query, *, cursor=None):
        """Query as the trusted owner. Scoped clients use the metadata/page operation."""
        return self._page(query, cursor, None)

    def _page(self, query, cursor, grant):
        _checkpoint()
        self._validate(query)
        with _phase("metadata_page"), self._lock, _storage():
            self._check()
            rowid = None if cursor is None else _resume(self._key, query, grant, cursor)
            if self._memory is None:
                result, summary = self._sql_page(query, rowid)
            else:
                result, summary = self._memory.page(query, rowid)
            if summary is not None and summary.count and summary.average is None:
                raise OverflowError("Cannot represent the metadata average.")
            token = None
            if len(result) > query.limit:
                result.pop()
                token = _cursor(self._key, query, grant, result[-1][0])
            kinds = tuple(self._fields[name] for name in query.columns)
            rows = tuple(MetadataRow(
                RevisionRef(ObjectId(obj, self._namespace), RevisionId(rev)),
                tuple(kind(value) for kind, value in zip(kinds, values)),
            ) for _, obj, rev, *values in result)
            _checkpoint()
            self._check()
            return MetadataPage(self._revision, query.columns, rows, token, summary, self.provider, self._origin)
