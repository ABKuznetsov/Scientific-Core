"""One local SQLite journal, one live scheduler, short serialized transactions."""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import RLock
from uuid import uuid4

from ..identity.keys import _check_identifier
from ..platform_storage import file_lock, sync_directory


class StreamCommitUnknown(OSError):
    """The owner must close, reopen and inspect before continuing."""
    def __init__(self, action):
        self.action = action
        super().__init__(f"Unconfirmed stream commit ({action}). Reopen the stream.")


@dataclass(frozen=True, slots=True)
class StreamEntry:
    index: int
    key: str
    state: str
    attempt: str | None
    error: str


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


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
_FINAL = ("succeeded", "failed", "cancelled")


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
        self._broken = False
        self._unknown = None
        with ExitStack() as stack:
            stack.enter_context(file_lock(root / "owner.lock"))
            mode = "rwc" if create else "rw"
            self.db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True,
                                      isolation_level=None, check_same_thread=False)
            stack.callback(self.db.close)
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

    def close(self):
        with self._lock:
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
    def transaction(self, action=None, *, initial=None):
        with self._lock:
            self.check()
            try:
                self.db.execute("BEGIN IMMEDIATE" if action else "BEGIN")
                head = initial
                if head is None:
                    row = self.db.execute("SELECT header, digest FROM owner WHERE singleton=1").fetchone()
                    if not row or sha256(row[0].encode()).hexdigest() != row[1]:
                        raise ValueError("Damaged stream header.")
                    head = json.loads(row[0])
                    if (type(head) is not dict or head.get("version") != 1 or
                            head.get("identity") != getattr(self, "identity", head.get("identity"))):
                        raise ValueError("Invalid stream identity or format.")
                yield head
                if action:
                    document = _json(head)
                    self.db.execute("INSERT OR REPLACE INTO owner VALUES(1,?,?)",
                                    (document, sha256(document.encode()).hexdigest()))
                    try:
                        self._commit(action)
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
            raise ValueError("Missing or damaged stream job.")
        return _Job(*row[:4], json.loads(row[4]), row[5], row[6])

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

    def verify(self, validate, memory_limit):
        """Validate all rows, even acknowledged identities, before enabling any worker."""
        with self.transaction() as head:
            if self.db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("Damaged stream database.")
            if (any(type(head[k]) is not int or head[k] < 0 for k in ("count", "finished", "acknowledged"))
                    or type(head["sealed"]) is not bool):
                raise ValueError("Invalid stream totals.")
            count = finished = acknowledged = 0
            active = []
            for row in self.db.execute(f"SELECT {_COLUMNS} FROM jobs ORDER BY idx"):
                job = self._read(row)
                _check_identifier(job.key, "Job")
                if job.index != count or job.state not in (*_FINAL, "acknowledged", "pending", "running"):
                    raise ValueError("Invalid stream history.")
                count += 1
                info = job.info
                if job.state in (*_FINAL, "acknowledged"):
                    if type(job.position) is not int or not 1 <= job.position <= head["finished"]:
                        raise ValueError("Invalid completion position.")
                    finished += 1
                elif job.position is not None:
                    raise ValueError("Unfinished job has a completion.")
                if job.state == "acknowledged":
                    if job.payload is not None or job.receipt is not None:
                        raise ValueError("Invalid acknowledged job.")
                    acknowledged += 1
                    continue
                if job.state == "pending":
                    validate(info["options"])
                if ((job.state in ("pending", "running") and
                     (job.payload is None or info["request"] != _digest(info["options"], job.payload)))
                        or (job.state == "succeeded") != (job.receipt is not None)
                        or len(job.receipt or b"") > min(memory_limit, info["options"]["result_reserve_bytes"])
                        or (job.state == "running" and not info["attempt"])):
                    raise ValueError("Inconsistent stream job.")
                active.append((job.entry(), job.position, info["options"]))
            if ((count, finished, acknowledged) != (head["count"], head["finished"], head["acknowledged"])
                    or len(active) > self.config["capacity"]):
                raise ValueError("Inconsistent stream counts.")
            delivery = head["delivery"]
            if delivery is not None:
                ready = {e.key for e, _, _ in active if e.state in _FINAL}
                keys = delivery["keys"]
                _check_identifier(delivery["id"], "Delivery")
                if (not 1 <= len(keys) <= self.config["batch_size"] or len(set(keys)) != len(keys)
                        or not set(keys).issubset(ready) or
                        sum(self.receipt_size(k) for k in keys) > min(memory_limit, self.config["result_bytes"])):
                    raise ValueError("Inconsistent stream delivery.")
            return head, active

    def submit_many(self, items, options, seal, action):
        requests = {}
        for key, payload in items:
            _check_identifier(key, "Job")
            if type(payload) is not bytes:
                raise TypeError("Stream input must be immutable bytes.")
            if key in requests:
                raise ValueError("Duplicate key in one input batch.")
            requests[key] = (payload, _digest(options, payload))
        accepted = []
        with self.transaction(action) as head:
            for key, (payload, request) in requests.items():
                try:
                    job = self.get(key)
                except KeyError:
                    if head["sealed"]:
                        raise ValueError("Input is sealed.")
                    if head["count"] - head["acknowledged"] >= self.config["capacity"]:
                        raise BufferError("Acknowledge a stream batch before submitting more work.")
                    info = dict(request=request, options=options, attempt=None, error="")
                    job = _Job(head["count"], key, "pending", None, info, payload)
                    self._save(job)
                    head["count"] += 1
                    accepted.append((key, job.index, True))
                else:
                    if job.info["request"] != request:
                        raise ValueError("Conflicting stream job key.")
                    accepted.append((key, job.index, False))
            if seal:
                head["sealed"] = True
        return accepted

    def claim(self, key):
        with self.transaction("claim"):
            job = self.get(key)
            if job.state != "pending":
                return None
            job.state = "running"
            job.info["attempt"] = uuid4().hex
            self._save(job)
            return job

    def finish(self, key, state, *, receipt=None, error="", attempt=None):
        with self.transaction("complete") as head:
            job = self.get(key)
            if attempt is not None and (job.state != "running" or job.info["attempt"] != attempt):
                raise ValueError("Expired stream attempt.")
            if job.state in _FINAL or job.state == "acknowledged":
                return False
            if state == "succeeded" and (type(receipt) is not bytes or
                    len(receipt) > job.info["options"]["result_reserve_bytes"]):
                raise ValueError("Incorrect result type or receipt size.")
            head["finished"] += 1
            job.state, job.position = state, head["finished"]
            # Keep the request fingerprint for duplicate detection. No further
            # execution may need the input after the terminal transition.
            job.payload, job.receipt = None, receipt
            job.info["error"] = error
            self._save(job)
            return True

    def retry(self, key, attempt):
        with self.transaction("retry"):
            job = self.get(key)
            if job.state != "running" or job.info["attempt"] != attempt:
                raise ValueError("Expired stream attempt.")
            job.state, job.info["attempt"] = "pending", None
            self._save(job)
            return job.info["options"]

    def offer(self, keys):
        with self.transaction("offer") as head:
            if head["delivery"] is not None:
                raise ValueError("Another batch is awaiting acknowledgement.")
            head["delivery"] = dict(id=uuid4().hex, keys=keys)
            return head["delivery"]

    def acknowledge(self, delivery):
        with self.transaction("acknowledge") as head:
            if head["delivery"] != delivery:
                raise ValueError("Stale delivery.")
            for key in delivery["keys"]:
                job = self.get(key)
                if job.state not in _FINAL:
                    raise ValueError("Invalid receipt.")
                job.state, job.payload, job.receipt = "acknowledged", None, None
                self._save(job)
            head["acknowledged"] += len(delivery["keys"])
            head["delivery"] = None
