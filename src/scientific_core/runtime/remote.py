"""Experimental durable handoff for a trusted, single-host remote-runtime simulator."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter_ns
from uuid import uuid4

from ..identity.keys import _check_identifier
from .retries import (AttemptSuperseded, LocalAttempt, LocalCommitUnknown, LocalRecovery, LocalRecoveryStatus,
                      _initialize, _claim)


@dataclass(frozen=True, slots=True)
class RemoteStep:
    step_id: str
    operation: str
    version: int
    after: tuple[str, ...] = ()
    executor: str | None = None

    def __post_init__(self):
        for value in (self.step_id, self.operation):
            _check_identifier(value, "Remote step identifier")
        if self.executor is not None:
            _check_identifier(self.executor, "Executor")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Expected an exact positive operation version.")
        if type(self.after) is not tuple or len(set(self.after)) != len(self.after):
            raise ValueError("Expected unique ordered dependencies.")
        for dep in self.after:
            _check_identifier(dep, "Dependency")


@dataclass(frozen=True, slots=True)
class WorkflowRequest:
    steps: tuple[RemoteStep, ...]
    payload: bytes
    executor: str = "default"

    def __post_init__(self):
        if type(self.steps) is not tuple or not self.steps or type(self.payload) is not bytes:
            raise ValueError("Expected an ordered nonempty plan and immutable input.")
        _check_identifier(self.executor, "Workflow executor")
        seen = set()
        for step in self.steps:
            if type(step) is not RemoteStep or step.step_id in seen or not seen.issuperset(step.after):
                raise ValueError("Duplicate step or unresolved dependency.")
            seen.add(step.step_id)


@dataclass(frozen=True, slots=True)
class ExecutionHandle:
    resource_id: str
    request_id: str

    def __post_init__(self):
        _check_identifier(self.resource_id, "Resource ID")
        _check_identifier(self.request_id, "Request ID")


class OutcomeUnknown(ConnectionError):
    """A runner lost contact after dispatch and cannot establish the outcome."""


@dataclass(frozen=True, slots=True)
class SchedulerObservation:
    dispatch_id: str
    state: str
    output: bytes | None = None
    error: str = ""

    def __post_init__(self):
        _check_identifier(self.dispatch_id, "Dispatch ID")
        if self.state not in ("unknown", "pending", "completed", "failed"):
            raise ValueError("Invalid scheduler observation.")
        if self.state == "completed":
            if type(self.output) is not bytes:
                raise TypeError("Completed observation requires immutable bytes.")
        elif self.output is not None:
            raise ValueError("Unexpected scheduler output.")
        if type(self.error) is not str or (self.state == "failed") != bool(self.error):
            raise ValueError("Only a failed observation carries an error message.")


@dataclass(frozen=True, slots=True)
class SchedulerAdapter:
    """Trusted scheduler functions: dispatch(key, payload, inputs) and observe(key)."""
    dispatch: object
    observe: object
    pass_trace: bool = False

    def __post_init__(self):
        if not callable(self.dispatch) or not callable(self.observe) or type(self.pass_trace) is not bool:
            raise TypeError("Expected scheduler dispatch and observation callbacks.")


@dataclass(frozen=True, slots=True)
class SchedulerAttempt:
    step_id: str
    dispatch_id: str
    trace_id: str | None
    state: str
    dispatch_ns: int | None
    observations: int
    observe_ns: int
    output_bytes: int | None


class DurableExecutor(LocalRecovery):
    """SQLite reference transport. Registry of trusted runners belongs to the service."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS resource (singleton INTEGER PRIMARY KEY, id TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO resource VALUES (1, ?)", (uuid4().hex,))
            self.resource_id, = db.execute("SELECT id FROM resource WHERE singleton=1").fetchone()
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, plan TEXT NOT NULL, payload BLOB NOT NULL,
                status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '')""")
            db.execute("""CREATE TABLE IF NOT EXISTS outputs (
                job TEXT NOT NULL, step TEXT NOT NULL, digest TEXT NOT NULL, data BLOB NOT NULL,
                PRIMARY KEY(job, step))""")

            db.execute("""CREATE TABLE IF NOT EXISTS dispatches (
                job TEXT PRIMARY KEY, step TEXT NOT NULL, token TEXT NOT NULL UNIQUE,
                executor TEXT NOT NULL, operation TEXT NOT NULL, version INTEGER NOT NULL,
                is_final INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS scheduler_attempts (
                job TEXT NOT NULL, step TEXT NOT NULL, token TEXT PRIMARY KEY, trace TEXT,
                state TEXT NOT NULL, dispatch_ns INTEGER, observations INTEGER NOT NULL DEFAULT 0,
                observe_ns INTEGER NOT NULL DEFAULT 0, output_bytes INTEGER)""")
            _initialize(db)

    @classmethod
    def reconnect(cls, path, handle):
        """Attach to an existing executor and request without creating any database or tables."""
        if type(handle) is not ExecutionHandle:
            raise TypeError("Expected an execution handle.")
        instance = cls.__new__(cls)
        instance.path = Path(path).resolve(strict=True)
        instance.resource_id = handle.resource_id
        instance.status(handle)
        return instance

    @contextmanager
    def _connection(self, handle, *, commit=None):
        if handle.resource_id != self.resource_id:
            raise ValueError("Execution handle belongs to another resource.")
        # Never create a replacement database when reconnecting to a missing service.
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db, db:
            if db.execute("SELECT id FROM resource WHERE singleton=1").fetchone() != (handle.resource_id,):
                raise ValueError("Resource identity changed.")
            yield db
            if commit is not None and db.in_transaction:
                from .diagnostics import _counters, _phase
                with _phase("executor_commit"):
                    try:
                        db.commit()
                    except sqlite3.Error as error:
                        if (metrics := _counters()) is not None:
                            metrics.commit_unknown += 1
                        raise LocalCommitUnknown(handle, commit, error) from error

    def submit(self, request_id, request, *, max_attempts=1):
        """A limit above one opts into direct, replay-safe execution with explicit retry."""
        handle = ExecutionHandle(self.resource_id, request_id)
        if type(request) is not WorkflowRequest:
            raise TypeError("Expected WorkflowRequest.")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 2**31 - 1:
            raise ValueError("Expected a positive local attempt limit.")
        document = {"format": 1, "executor": request.executor, "steps": [asdict(step) for step in request.steps]}
        if max_attempts > 1:
            document["max_attempts"] = max_attempts
        plan = json.dumps(document, sort_keys=True, separators=(",", ":"))
        with self._connection(handle) as db:
            db.execute("INSERT OR IGNORE INTO jobs(id,plan,payload,status) VALUES (?,?,?,'queued')",
                       (request_id, plan, request.payload))
            if db.execute("SELECT plan,payload FROM jobs WHERE id=?", (request_id,)).fetchone() != (plan, request.payload):
                raise ValueError("Conflicting execution request ID.")
        return handle

    def status(self, handle):
        with self._connection(handle) as db:
            row = db.execute("SELECT status,error FROM jobs WHERE id=?", (handle.request_id,)).fetchone()
            if row is None:
                raise KeyError(handle.request_id)
            return row

    def attempts(self, handle):
        """Return persisted scheduler timings, excluding payloads and error messages."""
        self.status(handle)
        with self._connection(handle) as db:
            return tuple(SchedulerAttempt(*row) for row in db.execute(
                """SELECT step,token,trace,state,dispatch_ns,observations,observe_ns,output_bytes
                   FROM scheduler_attempts WHERE job=? ORDER BY rowid""", (handle.request_id,)))

    def run(self, handle, runners):
        """Claim once. A crashed worker leaves running state for explicit reconciliation."""
        from .diagnostics import _phase
        with _phase("executor_run"):
            return self._run(handle, runners)

    def _run(self, handle, runners):
        key = handle.request_id
        with self._connection(handle, commit="claim") as db:
            claimed = db.execute("UPDATE jobs SET status='running' WHERE id=? AND status='queued'", (key,))
            if not claimed.rowcount:
                self.status(handle)
                return False
            plan, size = db.execute("SELECT plan,length(payload) FROM jobs WHERE id=?", (key,)).fetchone()
            document = json.loads(plan)
            token = _claim(db, key, document["max_attempts"]) if "max_attempts" in document else None
        return self._run_local(handle, token, document["steps"], size, runners, document["executor"])

    def _dispatch(self, handle, step, default, final, runner, payload, inputs):
        from .diagnostics import _trace_id
        from .retries import _check
        key = handle.request_id
        token = uuid4().hex
        trace = _trace_id()
        with self._connection(handle) as db:
            db.execute("INSERT INTO dispatches VALUES (?,?,?,?,?,?,?)",
                       (key, step["step_id"], token, step["executor"] or default,
                        step["operation"], step["version"], final))
            db.execute("UPDATE jobs SET status='waiting',error='' WHERE id=?", (key,))
            db.execute("""INSERT INTO scheduler_attempts(job,step,token,trace,state)
                          VALUES (?,?,?,?,'waiting')""", (key, step["step_id"], token, trace))
            _check()
        # Commit the correlation key before contacting the external scheduler.
        started = perf_counter_ns()
        try:
            runner.dispatch(token, payload, inputs, **({"trace_id": trace} if runner.pass_trace else {}))
        except Exception as error:
            duration = perf_counter_ns() - started
            with self._connection(handle) as db:
                db.execute("""UPDATE jobs SET status='unknown',error=? WHERE id=?
                              AND EXISTS (SELECT 1 FROM dispatches WHERE job=? AND token=?)""",
                           (str(error), key, key, token))
                db.execute("""UPDATE scheduler_attempts SET dispatch_ns=?,
                              state=CASE WHEN observations=0 THEN 'unknown' ELSE state END WHERE token=?""",
                           (duration, token))
            raise OutcomeUnknown("Dispatch outcome requires scheduler observation.") from error
        duration = perf_counter_ns() - started
        with self._connection(handle) as db:
            db.execute("UPDATE scheduler_attempts SET dispatch_ns=? WHERE token=?", (duration, token))
        return True

    def reconcile(self, handle, runners):
        """Observe only. Atomically consume a matching definitive scheduler answer."""
        key = handle.request_id
        with self._connection(handle) as db:
            row = db.execute("""SELECT d.step,d.token,d.executor,d.operation,d.version,d.is_final,a.trace
                                FROM dispatches d LEFT JOIN scheduler_attempts a ON a.token=d.token
                                WHERE d.job=?""",
                             (key,)).fetchone()
        if row is None:
            return self.status(handle)
        step, token, executor, operation, version, final, trace = row
        adapter = runners[executor, operation, version]
        from .diagnostics import _phase
        with _phase("scheduler_observe"):
            started = perf_counter_ns()
            observation = adapter.observe(token, **({"trace_id": trace} if adapter.pass_trace else {}))
            duration = perf_counter_ns() - started
        if type(observation) is not SchedulerObservation or observation.dispatch_id != token:
            raise ValueError("Scheduler observation does not match the durable dispatch ID.")
        with self._connection(handle) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT token FROM dispatches WHERE job=?", (key,)).fetchone() == (token,):
                state = observation.state
                db.execute("""INSERT OR IGNORE INTO scheduler_attempts(job,step,token,trace,state)
                              VALUES (?,?,?,?,?)""", (key, step, token, trace, state))
                db.execute("""UPDATE scheduler_attempts SET state=?, observations=observations+1,
                              observe_ns=observe_ns+?, output_bytes=? WHERE token=?""",
                           (state, duration, None if observation.output is None else len(observation.output), token))
                if state in ("completed", "failed"):
                    if state == "completed":
                        output = observation.output
                        db.execute("INSERT INTO outputs VALUES (?,?,?,?)", (key, step, sha256(output).hexdigest(), output))
                        state = "completed" if final else "queued"
                    db.execute("DELETE FROM dispatches WHERE job=? AND token=?", (key, token))
                elif state == "pending":
                    state = "waiting"
                db.execute("UPDATE jobs SET status=?,error=? WHERE id=?", (state, observation.error, key))
            return db.execute("SELECT status,error FROM jobs WHERE id=?", (key,)).fetchone()

    def manifest(self, handle):
        self.status(handle)
        with self._connection(handle) as db:
            return tuple(db.execute("SELECT step,digest,length(data) FROM outputs WHERE job=? ORDER BY rowid",
                                    (handle.request_id,)))

    def read(self, handle, step_id, *, max_bytes=None):
        if max_bytes is not None and (type(max_bytes) is not int or not 0 <= max_bytes < 2**63):
            raise ValueError("Invalid output byte limit.")
        with self._connection(handle) as db:
            row = db.execute("""SELECT digest, CASE WHEN length(data)<=? THEN data END
                               FROM outputs WHERE job=? AND step=?""",
                             (2**63 - 1 if max_bytes is None else max_bytes,
                              handle.request_id, step_id)).fetchone()
            if row is None:
                raise KeyError(step_id)
            digest, data = row
            if data is None:
                raise MemoryError("Executor output exceeds the delivery limit.")
            if sha256(data).hexdigest() != digest:
                raise ValueError("Remote output digest mismatch.")
            return data
