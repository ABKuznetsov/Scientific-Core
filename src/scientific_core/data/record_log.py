"""One local, append-only numeric recording. A transaction publishes a packet and its frontier."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import RLock

from ..identity.keys import _check_identifier
from ..lifecycle import ScopeClosed
from ..platform_storage import file_lock, sync_directory
from ..resources import ResourceBusy, StorageQuotaExceeded
from ..runtime.context import _active
from ..runtime.diagnostics import _phase, _counters
from .series import _check
from .streams import StreamConflict, StreamGap


class RecordingCorrupt(ValueError):
    """The committed recording cannot be validated in full."""


class RecordingIOError(OSError):
    """Local storage failure. Reopen after an uncertain transaction outcome."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class StreamLoss:
    first: int
    stop: int
    reason: str


@dataclass(frozen=True, slots=True)
class _State:
    registered: int = 0
    archived: int = 0
    pending: int | None = None
    attempts: int = 0
    connected: bool = True
    stored: int = 0
    packets: int = 0
    losses: int = 0
    lost: int = 0
    chain: str = ""


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True,
                      allow_nan=False).encode("ascii")


def _checksum(first, stop, reason, payload):
    h = sha256(_json([first, stop, reason]))
    h.update(payload)
    return h.digest()


def _extend(head, digest):
    return sha256(bytes.fromhex(head) + digest).hexdigest()


def _invalid():
    raise RecordingCorrupt("Invalid recording structure, interval or checksum.")


def _storage_error(error):
    code = getattr(error, "sqlite_errorcode", 0) & 255
    if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
        return RecordingCorrupt("Invalid recording database.")
    if code == sqlite3.SQLITE_FULL:
        return RecordingIOError("disk_full")
    if code in (sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_BUSY):
        return RecordingIOError("busy")
    return RecordingIOError("storage_error")


class _Registration:
    """Common source and sink protocol. Backends publish one new frontier atomically."""
    _adaptive = False

    def _update_queue(self, observation=None):
        self._lane.published(self.state.registered-self.state.archived,
                             len(self._sealed) if self._adaptive else 0, observation)

    def _publish(self, state, row=None, **options):
        # The log lock serializes each writer. The host limits overlapping
        # local commits, never the external sink or a consumer callback.
        with self._lane.write():
            self._commit_state(state, row, **options)

    def _commit_state(self, state, row=None, *, observation=None, **options):
        # Both the journal lock and a host I/O slot are held. Once here,
        # cancellation cannot interrupt a backend publication.
        self._store(state, row, **options)
        self._update_queue(observation)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._held.close()

    def _open(self):
        if self._closed:
            raise ScopeClosed("Recording closed.")
        if self._uncertain:
            raise RecordingIOError("reopen_required")

    def _validate(self, row):
        first, stop, reason, payload, digest = row
        if (type(first) is not int or type(stop) is not int or not 0 <= first < stop < 2**63
                or type(payload) is not bytes or type(digest) is not bytes):
            _invalid()
        n = stop-first
        if reason is None:
            if (n > self._batch or len(payload) != n*self._width+(n+7)//8
                    or n%8 and payload[-1] >> (n%8)):
                _invalid()
        else:
            if payload:
                _invalid()
            try:
                _check_identifier(reason, "Loss reason")
            except (TypeError, ValueError):
                _invalid()
        if _checksum(first, stop, reason, payload) != digest:
            _invalid()
        return row

    def _parse_state(self, raw):
        try:
            state = _State(**json.loads(raw))
            if _json(asdict(state)) != raw:
                _invalid()
        except (ValueError, TypeError):
            _invalid()
        if (type(state.attempts) is not int or state.attempts < 0
                or not self._external and state.attempts
                or type(state.connected) is not bool or any(type(n) is not int or n < 0 for n in
                (state.registered, state.archived, state.stored, state.packets, state.losses, state.lost))
                or state.archived > state.registered or state.pending is not None and
                (not state.attempts or type(state.pending) is not int
                 or not state.archived < state.pending <= state.registered
                 or state.pending-state.archived > self._batch)):
            _invalid()
        return state

    def append(self, first, stop, reason, payload, *, write_timeout=None, observation=None,
               following=()):
        digest = _checksum(first, stop, reason, payload)
        row = first, stop, reason, payload, digest
        tail = tuple((a, b, None, data, _checksum(a, b, None, data)) for a, b, data in following)
        with self._lane.admission(write_timeout, _active.get()) as admission:
            while True:
                # Replays and backpressure never queue behind an unrelated
                # disk write. Leave the journal available during the wait.
                with admission.inspect(self._lock), self._access() as state:
                    new = self._prepare_append(state, row)
                    if new is None:
                        return stop
                admission.check("recording_io")
                with self._lane.write(admission):
                    # Metadata writers can hold the journal while waiting for
                    # I/O. Never wait for them while occupying a disk slot.
                    if not self._lock.acquire(blocking=False):
                        if admission.immediate:
                            raise ResourceBusy("recording_writer")
                        continue
                    try:
                        with self._access() as current:
                            if current is not state:
                                new = self._prepare_append(current, row)
                                if new is None:
                                    return stop
                            # The owner may advance the archive or seal the segment
                            # between inspection and admission. Select the prefix now.
                            extra = ()
                            if tail:
                                new, extra = self._extend_input(new, row, tail)
                            if extra:
                                stop = new.registered
                                if observation:
                                    observation = (observation[0], stop-first, observation[2], 1+len(extra))
                                self._commit_state(new, row, observation=observation, following=extra)
                            else:
                                self._commit_state(new, row, observation=observation)
                    finally:
                        self._lock.release()
                if (metrics := _counters()) is not None:
                    metrics.written_blocks += 1 + len(extra)
                    metrics.written_bytes += len(payload) + sum(len(r[3]) for r in extra)
                return stop

    def _extend_input(self, state, row, tail):
        # Only the FIFO owner supplies consecutive, immutable rows. Never
        # refuse a valid head because a later packet needs more headroom.
        count = 0
        room = self._lane.max_samples
        for item in self._same_segment(row, tail):
            first, stop, _, payload, _ = item
            if first != state.registered:
                raise StreamGap(state.registered, first)
            if (room is not None and stop - state.archived > room) or len(payload) > self.limit-state.stored:
                break
            state = self._prepare_append(state, item)
            count += 1
        return state, tail[:count]

    def _same_segment(self, row, tail):
        return tail

    def _prepare_append(self, state, row):
        first, stop, reason, payload, digest = row
        if first > state.registered:
            raise StreamGap(state.registered, first)
        if first < state.registered:
            try:
                existing = self.data(first)
            except IndexError:
                _invalid()
            if existing != row[:4]:
                raise StreamConflict("Different packet at an existing recording position.")
            if (metrics := _counters()) is not None:
                metrics.receipt_replays += 1
            return None
        if reason is None and not state.connected:
            raise RecordingIOError("disconnected")
        if reason is None:
            self._lane.accept(stop-first)
        if len(payload) > self.limit-state.stored:
            raise StorageQuotaExceeded(len(payload), self.limit-state.stored)
        gap = reason is not None
        return replace(state, registered=stop, stored=state.stored+len(payload),
                       archived=stop if gap and state.archived == first else state.archived,
                       packets=state.packets+int(not gap), losses=state.losses+int(gap),
                       lost=state.lost+(stop-first if gap else 0), chain=_extend(state.chain,digest))

    def connect(self, connected, first=None):
        with self._access() as state:
            if connected:
                if first > state.registered:
                    raise StreamGap(state.registered, first)
                if first < state.registered:
                    raise StreamConflict("Reconnect at the registered stop.")
            if connected != state.connected:
                self._publish(replace(state, connected=connected))
            return state.registered

    def deliver(self, batch, sink):
        with _phase("recording_archive"):
            with self._access() as state:
                if (batch.first != state.archived or batch.stop > state.registered
                        or state.pending is not None and state.pending != batch.stop):
                    raise StreamConflict("Unexpected archive interval.")
                if sink is not None:
                    self._publish(replace(state, pending=batch.stop, attempts=state.attempts+1))
            # The sink may block, fail, or commit and lose the reply. Never hold
            # the database or FIFO lock while running external code.
            try:
                if sink is not None and sink(batch) is not True:
                    raise RecordingIOError("unconfirmed")
                self.confirm(batch.first, batch.stop, external=sink is not None)
                if (metrics := _counters()) is not None:
                    metrics.batch_requests += 1
            except BaseException:
                if sink is not None and (metrics := _counters()) is not None:
                    metrics.commit_unknown += 1
                raise
            return True

    def confirm(self, first, stop, *, external=True):
        with self._access() as state:
            if first != state.archived or external and state.pending != stop:
                raise StreamConflict("Archive confirmation does not match the outstanding delivery.")
            self._publish(replace(state, archived=self._skip_losses(stop), pending=None))

    def confirm_prefix(self, first, stop, batches):
        """Only for verified FIFO ranges backed by this local journal."""
        with _phase("recording_archive"):
            with self._access() as state:
                if (self._external or state.pending is not None or first != state.archived
                        or not first < stop <= state.registered):
                    raise StreamConflict("Unexpected local archive prefix.")
                self._publish(replace(state, archived=self._skip_losses(stop)))
            if (metrics := _counters()) is not None:
                metrics.batch_requests += batches


class _Log(_Registration):
    def __init__(self, directory, profile, *, create, limit, width, batch, lane):
        self._lane = lane
        self._profile = _json(profile)
        self._external = profile["sink"] is not None
        self._root = Path(directory).resolve()
        self._width, self._batch, self.limit = width, batch, limit
        self._lock = RLock()
        self._closed = self._uncertain = False
        self.state = _State()
        root = self._root
        if create:
            root.mkdir(parents=True, exist_ok=True)
        path = root / "recording.sqlite3"
        if not create and not path.is_file():
            raise FileNotFoundError(path)
        with ExitStack() as held, _phase("recording_open"):
            try:
                held.enter_context(file_lock(root / ".recording.lock"))
            except BlockingIOError as exc:
                raise ResourceBusy("recording_writer") from exc
            if create and any(p.name != ".recording.lock" for p in root.iterdir()):
                raise FileExistsError("Use an empty recording directory.")
            if not create and (path.is_symlink() or not path.stat().st_size):
                raise RecordingCorrupt("Expected a nonempty local recording database.")
            try:
                db = self.db = sqlite3.connect(path.as_uri() + ("?mode=rwc" if create else "?mode=rw"),
                                               uri=True, timeout=0, isolation_level=None,
                                               check_same_thread=False)
                held.callback(db.close)
                db.execute("PRAGMA trusted_schema=OFF")
                if db.execute("PRAGMA journal_mode=DELETE" if create else
                              "PRAGMA journal_mode").fetchone() != ("delete",):
                    raise RecordingCorrupt("Unexpected recording journal mode.")
                db.execute("PRAGMA synchronous=EXTRA")
                if db.execute("PRAGMA synchronous").fetchone() != (3,):
                    raise RecordingIOError("durability_unavailable")
                if create:
                    with self._transaction():
                        db.execute("CREATE TABLE frontier (id INTEGER PRIMARY KEY, profile BLOB, "
                                   "state BLOB, proof BLOB)")
                        db.execute("CREATE TABLE packets (first INTEGER PRIMARY KEY, stop INTEGER, "
                                   "reason TEXT, payload BLOB, digest BLOB)")
                        db.execute("CREATE INDEX losses ON packets(first) WHERE reason IS NOT NULL")
                        self._save(self.state)
                    sync_directory(root)
                    sync_directory(root.parent)
                else:
                    self._verify()
                self.checked_on_open = self.state.packets + self.state.losses
            except sqlite3.Error as exc:
                raise _storage_error(exc) from exc
            self._held = held.pop_all()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        committing = False
        try:
            yield
            committing = True
            with _phase("recording_sqlite_commit"):
                self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction:
                try:
                    self.db.execute("ROLLBACK")
                except sqlite3.Error:
                    self._uncertain = True
            elif committing:
                self._uncertain = True
            if self._uncertain:
                raise RecordingIOError("reopen_required")
            raise

    def _save(self, state):
        data = _json(asdict(state))
        proof = sha256(self._profile + data).digest()
        self.db.execute("INSERT OR REPLACE INTO frontier VALUES (1,?,?,?)",
                        (self._profile, data, proof))

    def _store(self, state, row=None, *, following=()):
        with self._transaction():
            if row:
                self.db.executemany("INSERT INTO packets VALUES (?,?,?,?,?)", (row, *following))
            self._save(state)
        self.state = state

    def _verify(self):
        if self.db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
            _invalid()
        objects = self.db.execute("SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")
        if set(objects) != {("table","frontier"), ("table","packets"), ("index","losses")}:
            _invalid()
        if self.db.execute("SELECT COUNT(*) FROM frontier").fetchone() != (1,):
            _invalid()
        row = self.db.execute("SELECT profile,state,proof FROM frontier WHERE id=1").fetchone()
        if not row:
            _invalid()
        profile, raw, proof = row
        if type(profile) is not bytes or type(raw) is not bytes or sha256(profile+raw).digest() != proof:
            _invalid()
        if profile != self._profile:
            raise StreamConflict("Recording identity, format, clock, batch bound or sink changed.")
        state = self._parse_state(raw)
        head, chain, count, stored, losses, lost = 0, "", 0, 0, 0, 0
        for row in self.db.execute("SELECT first,stop,reason,payload,digest FROM packets ORDER BY first"):
            _check()
            a, b, reason, data, digest = self._validate(row)
            if a != head:
                _invalid()
            if reason is not None:
                if a <= state.archived < b or state.pending and state.archived <= a < state.pending:
                    _invalid()
                losses += 1
                lost += b-a
            else:
                stored += len(data)
                count += 1
            head, chain = b, _extend(chain, digest)
            if (metrics := _counters()) is not None:
                metrics.proofs += 1
                metrics.stored_bytes += len(data)
        if ((head, chain, count, stored, losses, lost) !=
                (state.registered, state.chain, state.packets, state.stored, state.losses, state.lost)):
            _invalid()
        if stored > self.limit:
            raise StorageQuotaExceeded(stored, self.limit)
        self.state = state

    @contextmanager
    def _access(self):
        with self._lock:
            self._open()
            try:
                yield self.state
            except sqlite3.Error as exc:
                raise _storage_error(exc) from exc

    def data(self, at):
        """Fetch the single immutable record containing an absolute position."""
        with self._access():
            row = self.db.execute("SELECT first,stop,reason,payload,digest FROM packets "
                                  "WHERE first<=? ORDER BY first DESC LIMIT 1", (at,)).fetchone()
            if not row or self._validate(row)[1] <= at:
                raise IndexError("No recorded sample at this position.")
            return row[:4]

    def next_interval(self, at):
        # The owner never waits behind a producer's synchronous disk commit.
        if not self._lock.acquire(blocking=False):
            return None
        try:
            with self._access():
                row = self.db.execute("SELECT stop,reason FROM packets WHERE first<=? "
                                      "ORDER BY first DESC LIMIT 1", (at,)).fetchone()
                if not row or type(row[0]) is not int or row[0] <= at:
                    _invalid()
                if row[1] is not None:
                    loss = self.data(at)
                    if loss[0] != at:
                        _invalid()
                return row
        finally:
            self._lock.release()

    def losses(self, first, limit):
        with self._access():
            rows = self.db.execute("SELECT first,stop,reason,payload,digest FROM packets "
                                   "WHERE reason IS NOT NULL AND stop>? ORDER BY first LIMIT ?",
                                   (first, limit))
            return tuple(StreamLoss(*self._validate(row)[:3]) for row in rows)

    def last_loss(self, stop):
        with self._access():
            row = self.db.execute("SELECT stop FROM packets WHERE reason IS NOT NULL AND stop<=? "
                                  "ORDER BY first DESC LIMIT 1", (stop,)).fetchone()
            return row[0] if row else 0

    def _skip_losses(self, at):
        while True:
            row = self.db.execute("SELECT first,stop,reason,payload,digest FROM packets "
                                  "WHERE first=? AND reason IS NOT NULL", (at,)).fetchone()
            if not row:
                return at
            at = self._validate(row)[1]
