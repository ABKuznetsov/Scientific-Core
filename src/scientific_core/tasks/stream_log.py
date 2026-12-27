"""One local SQLite journal, one live scheduler, short serialized transactions."""
from collections import deque
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import Lock, RLock
from time import perf_counter
from uuid import uuid4

from ..identity.keys import _check_identifier
from ..platform_storage import file_lock, sync_directory
from ..runtime.diagnostics import _phase, _counters
from ..transport.disk import _checkpoint


class DeliveryBudgetError(ValueError):
    """The live group cannot fund verification or an indivisible delivery."""


class StreamOwnerBusy(BlockingIOError):
    """A cooperating scheduler already holds this queue's ownership lock."""


class StreamInvalid(ValueError):
    """The persisted queue failed a structural or integrity check."""


class StreamCommitUnknown(OSError):
    """The owner must close, reopen and inspect before continuing."""
    def __init__(self, action):
        self.action = action
        super().__init__(f"Unconfirmed stream commit ({action}). Reopen the stream.")


@dataclass(frozen=True, slots=True)
class StreamRecovery:
    """Verified opening snapshot and current immutable-input admission limits."""
    verified_jobs: int
    verified_bytes: int
    blocks: int
    window_bytes: int
    delivery_bytes: int
    blocked_inputs: int = 0
    required_input_bytes: int = 0
    input_limit_bytes: int = 0


@dataclass(frozen=True, slots=True)
class StreamEntry:
    index: int
    key: str
    state: str
    attempt: str | None
    error: str


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _job_info(raw):
    try:
        info = json.loads(raw)
    except (ValueError, TypeError) as error:
        raise StreamInvalid("Invalid stream metadata.") from error
    if (type(info) is not dict or type(info.get("options")) is not dict
            or not {"request", "attempt", "error"}.issubset(info)):
        raise StreamInvalid("Incomplete stream metadata.")
    return info


def _digest(fields, *blobs):
    digest = sha256(_json(fields).encode())
    for data in blobs:
        if data is not None and type(data) is not bytes:
            raise ValueError("Invalid stream data.")
        digest.update((-1 if data is None else len(data)).to_bytes(8, "big", signed=True))
        if data is not None:
            digest.update(data)
    return digest.hexdigest()


@dataclass(slots=True)
class _Job:
    index: int
    key: str
    state: str
    position: int | None
    info: dict
    payload: bytes | None
    receipt: bytes | None = None

    def entry(self):
        return StreamEntry(self.index, self.key, self.state, self.info["attempt"], self.info["error"])


_COLUMNS = "idx, key, state, position, info, payload, receipt, digest"
_METADATA = ("idx, key, state, position, info, digest, "
             "typeof(payload), length(payload), typeof(receipt), length(receipt)")
_WINDOW = 64 << 10
_INLINE = 1024  # Bounded control records, independent of the worker's bulk input.
_FINAL = ("succeeded", "failed", "cancelled")


@contextmanager
def _read_budget(group, size, *, whole=False):
    """Charge one short-lived verification window or one external verifier's receipt."""
    if not size:
        yield 0
        return
    from ..transport.memory import _allocation
    host = group._host
    task = _allocation.get()
    if task is not None:
        available = min(task.available, group.limits.memory_bytes)
        amount = size if whole else min(_WINDOW, size, available)
        if not 0 < amount <= available:
            raise DeliveryBudgetError("Insufficient task memory to verify the stream.")
        if task.budget is host.memory:
            with task.reserve(amount):
                yield amount
            return
    else:
        amount = size if whole else min(size, _WINDOW)
    with host._lock:
        available = host._capacity(group._path)
        if not whole:
            amount = min(amount, available)
        if amount > available or (not amount and (whole or size > _INLINE or task is not None)):
            raise DeliveryBudgetError("Insufficient group memory to verify the stream.")
        group._results(amount)
    try:
        # A tiny control record can still be checked one byte at a time
        # while another owner temporarily holds all delivery capacity.
        if task is None:
            yield amount or 1
        else:
            with task.reserve(amount):
                yield amount
    finally:
        with host._lock:
            group._results(-amount)


@dataclass(slots=True)
class _Write:
    action: str
    key: str
    attempt: str | None = None
    receipt: bytes | None = None
    result: _Job | bool | None = None
    error: str = ""
    done: bool = False


class StreamLog:
    def __init__(self, directory, operation, *, create, config, stream_id):
        _check_identifier(operation, "Operation")
        root = Path(directory).resolve()
        if create:
            root.mkdir()
        path = root / "stream.sqlite"
        if not create and not path.is_file():
            raise FileNotFoundError(path)
        self._lock = RLock()
        self._arrivals = Lock()
        self._writes = deque()
        self._commit_seconds = 0.
        self._broken = False
        self._unknown = None
        self._active = False
        with ExitStack() as stack:
            with _phase("stream_owner_lock"):
                try:
                    stack.enter_context(file_lock(root / "owner.lock"))
                except BlockingIOError as error:
                    raise StreamOwnerBusy(*error.args) from error
            mode = "rwc" if create else "rw"
            self.db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True,
                                      isolation_level=None, check_same_thread=False)
            stack.callback(self.db.close)
            # owner.lock already excludes other schedulers. Acquire SQLite's
            # locks once, before reading a possible crash-recovery WAL.
            self.db.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()
            self.db.execute("PRAGMA synchronous=FULL")
            if create:
                self.identity = uuid4().hex
                with self.transaction("create", initial=dict(version=1, identity=self.identity,
                        operation=operation, config=config, count=0, finished=0, sealed=False,
                        acknowledged=0, delivery=None)):
                    self.db.execute("CREATE TABLE owner (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                                    "header TEXT NOT NULL, digest TEXT NOT NULL)")
                    self.db.execute("""CREATE TABLE jobs (idx INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL,
                        state TEXT NOT NULL, position INTEGER UNIQUE, info TEXT NOT NULL, payload BLOB,
                        receipt BLOB, digest TEXT NOT NULL)""")
                    self.db.execute("CREATE INDEX outstanding ON jobs(position) WHERE state != 'acknowledged'")
                sync_directory(root)
                sync_directory(root.parent)
            with self.transaction() as head:
                self.identity = head["identity"]
                _check_identifier(self.identity, "Stream")
                if head["operation"] != operation or stream_id is not None and self.identity != stream_id:
                    raise ValueError("Different stream or operation.")
                self.config = head["config"]
            self._stack = stack.pop_all()

    def activate(self):
        """Switch only a verified local queue to the single-owner write path."""
        with self._lock, _phase("stream_activate"):
            mode = self.db.execute("PRAGMA journal_mode=WAL").fetchone()
            if mode != ("wal",) or self.db.execute("PRAGMA synchronous").fetchone() != (2,):
                raise sqlite3.OperationalError("Durable stream requires synchronous WAL")
            self._active = True
            self.db.execute("PRAGMA wal_autocheckpoint=256").fetchone()
            self.db.execute("PRAGMA journal_size_limit=1048576").fetchone()
            # Finish the transition from the rollback-mode verification
            # reader even if this session will only inspect completed jobs.
            self.db.execute("BEGIN IMMEDIATE")
            self.db.rollback()

    def _checkpoint(self):
        # Before releasing owner.lock, make the closed database portable again.
        if self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() != (0, 0, 0):
            raise sqlite3.OperationalError("Incomplete stream checkpoint")
        if self.db.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
            raise sqlite3.OperationalError("Stream has not left WAL mode")

    def close(self):
        with self._lock:
            try:
                if self._active and not self._broken:
                    with _phase("stream_checkpoint"):
                        self._checkpoint()
            finally:
                self._active = False
                self._stack.close()

    def _commit(self, action):
        self.db.commit()

    def check(self):
        with self._lock:
            if self._unknown is not None:
                raise StreamCommitUnknown(self._unknown)
            if self._broken:
                raise RuntimeError("Reopen the stream after a storage failure.")

    @contextmanager
    def transaction(self, action=None, *, initial=None, grouped=0):
        with self._lock:
            self.check()
            try:
                self.db.execute("BEGIN IMMEDIATE" if action else "BEGIN")
                changes = self.db.total_changes
                head = initial
                if head is None:
                    row = self.db.execute("SELECT header, digest FROM owner WHERE singleton=1").fetchone()
                    if not row or type(row[0]) is not str or sha256(row[0].encode()).hexdigest() != row[1]:
                        raise StreamInvalid("Damaged stream header.")
                    try:
                        head = json.loads(row[0])
                    except ValueError as error:
                        raise StreamInvalid("Invalid stream header.") from error
                    if (type(head) is not dict or type(head.get("version")) is not int or
                            head["version"] not in (1, 2) or
                            head.get("identity") != getattr(self, "identity", head.get("identity"))):
                        raise StreamInvalid("Invalid stream identity or format.")
                yield head
                if action:
                    document = _json(head)
                    if initial is not None or document != row[0]:
                        self.db.execute("INSERT OR REPLACE INTO owner VALUES(1,?,?)",
                                        (document, sha256(document.encode()).hexdigest()))
                    elif self.db.total_changes == changes:
                        # A duplicate request can be answered from the verified
                        # row. A claim still commits its change to jobs.
                        self.db.rollback()
                        return
                    try:
                        with _phase("stream_commit." + action):
                            if grouped and (metrics := _counters()) is not None:
                                metrics.batch_requests += grouped
                            start = perf_counter()
                            self._commit(action)
                            if action != "create":
                                elapsed = perf_counter() - start
                                self._commit_seconds = (.75 * self._commit_seconds + .25 * elapsed
                                                        if self._commit_seconds else elapsed)
                    except (sqlite3.Error, OSError) as exc:
                        self._unknown = action
                        self._broken = True
                        raise StreamCommitUnknown(action) from exc
                else:
                    self.db.rollback()
            except BaseException as exc:
                if isinstance(exc, (sqlite3.Error, OSError)):
                    self._broken = True
                if self.db.in_transaction:
                    self.db.rollback()
                raise

    def _save(self, job):
        args = (job.index, job.key, job.state, job.position, _json(job.info))
        digest = _digest((self.identity, *args), job.payload, job.receipt)
        self.db.execute("""INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(idx) DO UPDATE SET state=excluded.state, position=excluded.position,
            info=excluded.info, payload=excluded.payload, receipt=excluded.receipt, digest=excluded.digest""",
            (*args, job.payload, job.receipt, digest))

    def _read(self, row):
        if not row or row[7] != _digest((self.identity, *row[:5]), row[5], row[6]):
            raise StreamInvalid("Missing or damaged stream job.")
        return _Job(*row[:4], _job_info(row[4]), row[5], row[6])

    def get(self, key):
        _check_identifier(key, "Job")
        row = self.db.execute(f"SELECT {_COLUMNS} FROM jobs WHERE key=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        return self._read(row)

    def receipt_size(self, key):
        row = self.db.execute("SELECT length(receipt) FROM jobs WHERE key=?", (key,)).fetchone()
        if row is None:
            raise ValueError("Missing stream receipt.")
        return row[0] or 0

    def _checked_metadata(self, row, window, metrics=None, replacement=None):
        """Verify the original v1/v2 framing without fetching either BLOB as a column."""
        index, key, state, position, raw, expected, ptype, payload, rtype, receipt = row
        if ptype not in ("blob", "null") or rtype not in ("blob", "null"):
            raise StreamInvalid("Invalid stream data.")
        info = _job_info(raw)
        digest = sha256(_json((self.identity, index, key, state, position, raw)).encode())
        # A pending input participates in two distinct digests. Feed both from
        # the same bytes. SQL NULL and a zero-length BLOB have different frames.
        request = sha256(_json(info["options"]).encode()) if state in ("pending", "running") else None
        for column, size in (("payload", payload), ("receipt", receipt)):
            prefix = (-1 if size is None else size).to_bytes(8, "big", signed=True)
            digest.update(prefix)
            if replacement is not None:
                replacement.update(prefix)
            check_input = request is not None and column == "payload"
            if check_input:
                request.update(prefix)
            if not size:
                continue
            with self.db.blobopen("jobs", column, index, readonly=True) as blob:
                if len(blob) != size or window <= 0:
                    raise StreamInvalid("Invalid stream field length.")
                remaining = size
                while remaining:
                    if not self._active:
                        _checkpoint()
                    amount = min(window, remaining)
                    block = blob.read(amount)
                    if len(block) != amount:
                        raise StreamInvalid("Incomplete stream field.")
                    digest.update(block)
                    if replacement is not None:
                        replacement.update(block)
                    if check_input:
                        request.update(block)
                    del block
                    remaining -= amount
                    if metrics is not None:
                        metrics.blocks += 1
                        metrics.verified_bytes += amount
        if digest.hexdigest() != expected or (request is not None and (
                payload is None or request.hexdigest() != info["request"])):
            raise StreamInvalid("Missing or damaged stream job.")
        return _Job(index, key, state, position, info, None)

    def _fields(self, key):
        _check_identifier(key, "Job")
        row = self.db.execute(f"SELECT {_METADATA} FROM jobs WHERE key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return row

    def metadata(self, key, *, group=None):
        """Read a job for inspection or replacement without loading its old data."""
        row = self._fields(key)
        if group is not None:
            with _read_budget(group, max(row[7] or 0, row[9] or 0)) as window:
                return self._checked_metadata(row, window)
        return self._checked_metadata(row, self._window)

    def verify(self, validate, group):
        """Validate all rows, even acknowledged identities, before enabling any worker."""
        memory_limit = group.limits.memory_bytes
        self._window = min(_WINDOW, max(1, memory_limit))
        with self.transaction() as head, _phase("stream_verify"):
            metrics = _counters()
            if self.db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise StreamInvalid("Damaged stream database.")
            if (any(type(head[k]) is not int or head[k] < 0 for k in ("count", "finished", "acknowledged"))
                    or type(head["sealed"]) is not bool):
                raise StreamInvalid("Invalid stream totals.")
            count = finished = acknowledged = 0
            verified = blocks = peak = delivery_size = 0
            active = []
            for row in self.db.execute(f"SELECT {_METADATA} FROM jobs ORDER BY idx"):
                payload, receipt = row[7], row[9]
                if receipt is not None and receipt > memory_limit:
                    raise DeliveryBudgetError("Stored receipt exceeds the current group memory limit.")
                with _read_budget(group, max(payload or 0, receipt or 0)) as window:
                    job = self._checked_metadata(row, window, metrics)
                    peak = max(peak, window)
                    for size in (payload, receipt):
                        if size:
                            verified += size
                            blocks += (size + window - 1) // window
                _check_identifier(job.key, "Job")
                if job.index != count or job.state not in (*_FINAL, "acknowledged", "pending", "running"):
                    raise StreamInvalid("Invalid stream history.")
                count += 1
                info = job.info
                resources = info["options"]
                if "disk_bytes" in resources or "files" in resources:
                    if (head["version"] != 2 or any(type(resources.get(k)) is not int or resources[k] < 0
                                                    for k in ("disk_bytes", "files"))
                            or not (resources["disk_bytes"] or resources["files"])):
                        raise StreamInvalid("Invalid stream disk request.")
                automatic = info.get("automatic_reserve")
                if "automatic_reserve" in info and (type(automatic) is not bool or
                        automatic and info["options"]["result_reserve_bytes"] != self.config["receipt_bytes"]):
                    raise StreamInvalid("Invalid stream receipt policy.")
                if job.state in (*_FINAL, "acknowledged"):
                    if type(job.position) is not int or not 1 <= job.position <= head["finished"]:
                        raise StreamInvalid("Invalid completion position.")
                    finished += 1
                elif job.position is not None:
                    raise StreamInvalid("Unfinished job has a completion.")
                if job.state == "acknowledged":
                    if payload is not None or receipt is not None:
                        raise StreamInvalid("Invalid acknowledged job.")
                    acknowledged += 1
                    continue
                if job.state == "pending":
                    validate(info["options"], automatic)
                if ((job.state in ("pending", "running")) != (payload is not None)
                        or (job.state == "succeeded") != (receipt is not None)
                        or (receipt or 0) > info["options"]["result_reserve_bytes"]
                        or (job.state == "running" and not info["attempt"])):
                    raise StreamInvalid("Inconsistent stream job.")
                active.append((job.entry(), job.position, info["options"], payload))
                if len(active) > self.config["capacity"]:
                    raise StreamInvalid("Inconsistent stream counts.")
            if ((count, finished, acknowledged) != (head["count"], head["finished"], head["acknowledged"])
                    or len(active) > self.config["capacity"]):
                raise StreamInvalid("Inconsistent stream counts.")
            delivery = head["delivery"]
            if delivery is not None:
                ready = {e.key for e, _, _, _ in active if e.state in _FINAL}
                keys = delivery["keys"]
                _check_identifier(delivery["id"], "Delivery")
                if (not 1 <= len(keys) <= self.config["batch_size"] or len(set(keys)) != len(keys)
                        or not set(keys).issubset(ready)):
                    raise StreamInvalid("Inconsistent stream delivery.")
                delivery_size = sum(self.receipt_size(k) for k in keys)
                if delivery_size > self.config["result_bytes"]:
                    raise StreamInvalid("Inconsistent stream delivery.")
                if delivery_size > memory_limit:
                    raise DeliveryBudgetError("Unacknowledged delivery exceeds the current group memory limit.")
            return head, active, StreamRecovery(count, verified, blocks, peak, delivery_size)

    def submit_many(self, items, options, seal, action, automatic, validate, *, delivery=None):
        requests = {}
        for key, payload in items:
            _check_identifier(key, "Job")
            if type(payload) is not bytes:
                raise TypeError("Stream input must be immutable bytes.")
            if key in requests:
                raise ValueError("Duplicate key in one input batch.")
            requests[key] = (payload, _digest(options, payload))
        accepted = []
        validated = False
        with self.transaction(action) as head:
            if delivery is not None:
                self._acknowledge(head, delivery)
            for key, (payload, request) in requests.items():
                try:
                    job = self.metadata(key)
                except KeyError:
                    if head["sealed"]:
                        raise ValueError("Input is sealed.")
                    if not validated:
                        validate(options, automatic)
                        validated = True
                    if head["count"] - head["acknowledged"] >= self.config["capacity"]:
                        from ..resources import ResourceBusy
                        raise ResourceBusy("outstanding")
                    if "disk_bytes" in options:
                        # Upgrade atomically with the first disk grant specification.
                        # A v1 reader must never run the job without that grant.
                        head["version"] = 2
                    info = dict(request=request, options=options, automatic_reserve=automatic,
                                attempt=None, error="")
                    job = _Job(head["count"], key, "pending", None, info, payload)
                    self._save(job)
                    head["count"] += 1
                    accepted.append((key, job.index, len(payload)))
                else:
                    # Original v1 rows stored only the effective numeric limit. An
                    # omitted limit reuses that number without changing the old job.
                    policy = job.info.get("automatic_reserve")
                    if policy is None and automatic and job.info["request"] != request:
                        original = job.info["options"]["result_reserve_bytes"]
                        request = _digest(dict(options, result_reserve_bytes=original), payload)
                    if (policy is not None and policy != automatic) or job.info["request"] != request:
                        from ..data import StreamConflict
                        raise StreamConflict("Conflicting stream job key.")
                    accepted.append((key, job.index, None))
            if seal:
                head["sealed"] = True
        return accepted

    def _worker_write(self, request):
        # A writer arriving during another commit queues its intent without
        # blocking the connection. The next lock holder drains one bounded
        # cohort at a time. Never wait for another job to fill a cohort.
        with self._arrivals:
            self._writes.append(request)
        with self._lock:
            if self._broken:
                with self._arrivals:
                    self._writes.clear()
                self.check()
            while not request.done:
                with self._arrivals:
                    group = [self._writes.popleft() for _ in range(min(16, len(self._writes)))]
                action = group[0].action if len(group) == 1 else "group"
                try:
                    with self.transaction(action, grouped=len(group)) as head:
                        for item in group:
                            job = self.get(item.key) if item.action == "claim" else self.metadata(item.key)
                            if item.action == "claim":
                                if job.state == "pending":
                                    job.state = "running"
                                    job.info["attempt"] = uuid4().hex
                                    self._save(job)
                                    item.result = job
                            elif job.state != "running" or job.info["attempt"] != item.attempt:
                                item.error = "Expired stream attempt."
                            elif (type(item.receipt) is not bytes or
                                  len(item.receipt) > job.info["options"]["result_reserve_bytes"]):
                                item.error = "Incorrect result type or receipt size."
                            else:
                                item.result = self._finish(head, job, "succeeded", item.receipt, "")
                    # Publish to workers only after the common COMMIT returns.
                    for item in group:
                        item.done = True
                except BaseException:
                    self._broken = True
                    with self._arrivals:
                        self._writes.clear()
                    raise
            if request.error:
                raise ValueError(request.error)
            return request.result

    def claim(self, key):
        return self._worker_write(_Write("claim", key))

    def finish(self, key, state, *, receipt=None, error="", attempt=None):
        if attempt is not None and state == "succeeded":
            return self._worker_write(_Write("complete", key, attempt, receipt))
        with self.transaction("complete") as head:
            job = self.metadata(key)
            if attempt is not None and (job.state != "running" or job.info["attempt"] != attempt):
                raise ValueError("Expired stream attempt.")
            return self._finish(head, job, state, receipt, error)

    def _finish(self, head, job, state, receipt, error):
        if job.state in _FINAL or job.state == "acknowledged":
            return False
        if state == "succeeded" and (type(receipt) is not bytes or
                len(receipt) > job.info["options"]["result_reserve_bytes"]):
            raise ValueError("Incorrect result type or receipt size.")
        head["finished"] += 1
        job.state, job.position = state, head["finished"]
        job.payload, job.receipt = None, receipt
        job.info["error"] = error
        self._save(job)
        return True

    def retry(self, key, attempt, *, unstarted=False):
        with self.transaction("retry"):
            row = self._fields(key)
            index, _, state, position, raw = row[:5]
            if unstarted and state == "cancelled":
                # An explicit cancellation was already published by the owner.
                self._checked_metadata(row, self._window)
                return
            info = _job_info(raw)
            if state != "running" or info["attempt"] != attempt:
                raise ValueError("Expired stream attempt.")
            info["attempt"] = None
            updated = _json(info)
            digest = sha256(_json((self.identity, index, key, "pending", position, updated)).encode())
            self._checked_metadata(row, self._window, replacement=digest)
            self.db.execute("UPDATE jobs SET state='pending', info=?, digest=? WHERE idx=?",
                            (updated, digest.hexdigest(), index))
            return info["options"], row[7]

    def offer(self, keys):
        with self.transaction("offer") as head:
            if head["delivery"] is not None:
                raise ValueError("Another batch is awaiting acknowledgement.")
            head["delivery"] = dict(id=uuid4().hex, keys=keys)
            return head["delivery"]

    def acknowledge(self, delivery):
        with self.transaction("acknowledge") as head:
            self._acknowledge(head, delivery)

    def _acknowledge(self, head, delivery):
        if head["delivery"] != delivery:
            raise ValueError("Stale delivery.")
        for key in delivery["keys"]:
            job = self.metadata(key)
            if job.state not in _FINAL:
                raise ValueError("Invalid receipt.")
            job.state, job.payload, job.receipt = "acknowledged", None, None
            self._save(job)
        head["acknowledged"] += len(delivery["keys"])
        head["delivery"] = None
