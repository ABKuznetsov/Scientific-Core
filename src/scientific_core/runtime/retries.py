"""Bounded recovery for explicitly replayable local work in DurableExecutor."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from hashlib import sha256
import json
import sqlite3
from time import perf_counter_ns
from uuid import uuid4

from .context import _active
from .diagnostics import _counters, _phase, _trace_id
from ..identity.keys import _check_identifier
from ..transport.memory import _hold_payload


class AttemptSuperseded(RuntimeError):
    """Another owner has retired this attempt. Its output cannot be published."""


class LocalCommitUnknown(sqlite3.OperationalError):
    """A local executor commit did not acknowledge. Inspect the same handle before acting."""
    def __init__(self, handle, operation, cause):
        self.handle = handle
        self.operation = operation
        self.sqlite_errorcode = getattr(cause, "sqlite_errorcode", None)
        self.sqlite_errorname = getattr(cause, "sqlite_errorname", None)
        super().__init__("Local executor commit acknowledgement lost. Inspect the recorded attempt.")


@dataclass(frozen=True, slots=True)
class LocalAttempt:
    number: int
    attempt_id: str
    trace_id: str | None
    state: str
    completed_steps: int
    output_bytes: int
    elapsed_ns: int | None


@dataclass(frozen=True, slots=True)
class LocalRecoveryStatus:
    """Consistent observation of a replay-safe direct job, without result payloads."""
    state: str
    attempts: tuple[LocalAttempt, ...]
    remaining_attempts: int
    completed_steps: int
    verified_bytes: int
    next_step: str | None
    action: str


def _attempts(db, key):
    return tuple(LocalAttempt(*row) for row in db.execute(
        """SELECT number,token,trace,state,steps,output_bytes,elapsed_ns
           FROM local_attempts WHERE job=? ORDER BY number""", (key,)))


def _verify_blob(db, rowid, size, expected):
    digest = sha256()
    ctx = _active.get()
    chunk = min(65536, size)
    if ctx is not None and ctx.memory_available is not None and size:
        chunk = min(chunk, max(1, ctx.memory_available))
    with _hold_payload(None, chunk), db.blobopen("outputs", "data", rowid, readonly=True) as blob:
        if len(blob) != size:
            raise ValueError("Inconsistent local output length.")
        remaining = size
        while remaining:
            _check()
            block = blob.read(min(chunk, remaining))
            if not block:
                raise ValueError("Truncated local output.")
            digest.update(block)
            remaining -= len(block)
            del block
    if digest.hexdigest() != expected:
        raise ValueError("Local output digest mismatch.")


def _verify_attempts(attempts, status, limit):
    if type(limit) is not int or not 2 <= limit <= 2**31 - 1 or len(attempts) > limit:
        raise ValueError("Expected a replay-safe local request.")
    for i, attempt in enumerate(attempts, 1):
        _check_identifier(attempt.attempt_id, "Attempt ID")
        if (attempt.number != i or type(attempt.completed_steps) is not int or attempt.completed_steps < 0
                or type(attempt.output_bytes) is not int or attempt.output_bytes < 0
                or i < len(attempts) and attempt.state not in ("failed", "cancelled", "interrupted")):
            raise ValueError("Invalid local attempt history.")
    last = attempts[-1].state if attempts else None
    if status == "queued":
        if last in (None, "failed", "cancelled", "interrupted") and len(attempts) < limit:
            return "run"
    elif status == "failed" and last == "interrupted" and len(attempts) == limit:
        return "exhausted"
    elif status == last:
        if status in ("failed", "cancelled"):
            return "retry" if len(attempts) < limit else "exhausted"
        if status in ("running", "completed", "unknown"):
            return {"running": "check_worker", "completed": "deliver", "unknown": "reconcile"}[status]
    raise ValueError("Job and attempt states disagree.")


def _observe(db, key, request):
    from .remote import RemoteStep, WorkflowRequest
    row = db.execute("SELECT plan,status FROM jobs WHERE id=?", (key,)).fetchone()
    if row is None:
        raise KeyError(key)
    raw, status = row
    plan = json.loads(raw)
    if type(plan) is not dict or set(plan) != {"format", "steps", "executor", "max_attempts"} or plan["format"] != 1:
        raise ValueError("Expected a replay-safe local request.")
    steps = tuple(RemoteStep(**{**s, "after": tuple(s["after"])}) for s in plan["steps"])
    WorkflowRequest(steps, b"", plan["executor"])
    if request is not None:
        if type(request) is not WorkflowRequest:
            raise TypeError("Expected the original WorkflowRequest.")
        if (request.steps != steps or request.executor != plan["executor"] or
                not db.execute("SELECT 1 FROM jobs WHERE id=? AND payload=?", (key, request.payload)).fetchone()):
            raise ValueError("Stored job differs from the original request.")
    attempts = _attempts(db, key)
    limit = plan["max_attempts"]
    action = _verify_attempts(attempts, status, limit)
    manifest = tuple(db.execute("""SELECT rowid,step,digest,length(data) FROM outputs
                                   WHERE job=? ORDER BY rowid""", (key,)))
    count = len(manifest)
    if (count > len(steps) or (status == "completed") != (count == len(steps))
            or sum(a.completed_steps for a in attempts) != count):
        raise ValueError("Inconsistent completed step count.")
    sizes = {}
    offset = 0
    for attempt in attempts:
        end = offset + attempt.completed_steps
        if sum(item[3] for item in manifest[offset:end]) != attempt.output_bytes:
            raise ValueError("Inconsistent output byte accounting.")
        offset = end
    for step, (rowid, name, digest, size) in zip(steps, manifest):
        _check()
        if step.step_id != name:
            raise ValueError("Inconsistent output prefix.")
        _verify_blob(db, rowid, size, digest)
        sizes[name] = size
    verified = sum(sizes.values())
    if (metrics := _counters()) is not None:
        metrics.verified_bytes += verified
    next_step = None if count == len(steps) else steps[count].step_id
    return LocalRecoveryStatus(status, attempts, limit - len(attempts), count, verified, next_step, action), sizes


def _initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS local_attempts (
        job TEXT NOT NULL, number INTEGER NOT NULL, token TEXT NOT NULL UNIQUE,
        trace TEXT, state TEXT NOT NULL, steps INTEGER NOT NULL DEFAULT 0,
        output_bytes INTEGER NOT NULL DEFAULT 0, elapsed_ns INTEGER,
        PRIMARY KEY(job, number))""")


def _claim(db, key, limit):
    if type(limit) is not int or limit < 2:
        raise ValueError("Invalid local attempt limit.")
    count, previous = db.execute("SELECT COUNT(*),COALESCE(MAX(number),0) FROM local_attempts WHERE job=?",
                                 (key,)).fetchone()
    if previous != count or count >= limit:
        raise ValueError("Inconsistent local attempt history.")
    token = uuid4().hex
    db.execute("INSERT INTO local_attempts(job,number,token,trace,state) VALUES(?,?,?,?,'running')",
               (key, count + 1, token, _trace_id()))
    return token


def _check():
    context = _active.get()
    if context is not None:
        context.checkpoint()


def _record(db, key, token, started, state, *, output=None):
    """One SQLite write transaction fences all outputs and terminal transitions."""
    if token is not None:
        n = 0 if output is None else len(output[1])
        updated = db.execute("""UPDATE local_attempts SET state=?,steps=steps+?,output_bytes=output_bytes+?,
                              elapsed_ns=? WHERE job=? AND token=? AND state='running'
                              AND number=(SELECT MAX(number) FROM local_attempts WHERE job=?)
                              AND EXISTS(SELECT 1 FROM jobs WHERE id=? AND status='running')""",
                             (state, int(output is not None), n, perf_counter_ns() - started, key, token, key, key))
        if updated.rowcount != 1:
            raise AttemptSuperseded("Local attempt is no longer active.")
    if output is not None:
        step, data = output
        db.execute("INSERT INTO outputs VALUES (?,?,?,?)", (key, step, sha256(data).hexdigest(), data))
    if state != "running":
        db.execute("UPDATE jobs SET status=?,error='' WHERE id=?", (state, key))
    if output is not None:
        _check()  # A cancellation during hashing or a SQLite lock wait rolls back the step.


class LocalRecovery:
    """Optional operations for one executor database. No implicit retries."""

    def local_attempts(self, handle):
        """Return ordered, payload-free observations for opt-in local execution."""
        self.status(handle)
        with self._connection(handle) as db:
            return _attempts(db, handle.request_id)

    def inspect_local(self, handle, *, request=None):
        """Verify one SQLite snapshot. No claiming, requeueing, execution or delivery."""
        with _phase("executor_verify"), self._connection(handle) as db:
            _check()
            db.execute("BEGIN")
            return _observe(db, handle.request_id, request)[0]

    def retry(self, handle, attempt_id, *, interrupted=False):
        """Requeue exactly one observed attempt. Explicitly retire an abandoned worker."""
        _check_identifier(attempt_id, "Attempt ID")
        if type(interrupted) is not bool:
            raise TypeError("Expected an explicit interruption flag.")
        key = handle.request_id
        with _phase("executor_retry"), self._connection(handle, commit="retry") as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT j.plan,j.status,a.token,a.state,a.number FROM jobs j
                                JOIN local_attempts a ON j.id=a.job WHERE j.id=?
                                ORDER BY a.number DESC LIMIT 1""", (key,)).fetchone()
            if row is None:
                return False
            plan, status, token, state, number = row
            if token != attempt_id or status != state:
                return False
            if state == "running" and interrupted:
                db.execute("UPDATE local_attempts SET state='interrupted' WHERE token=?", (token,))
                db.execute("UPDATE jobs SET status='failed',error='Interrupted' WHERE id=?", (key,))
            elif state not in ("failed", "cancelled"):
                return False
            if number >= json.loads(plan).get("max_attempts", 1):
                return False
            db.execute("UPDATE jobs SET status='queued',error='' WHERE id=?", (key,))
            _check()
            return True

    def _run_local(self, handle, token, steps, payload_size, runners, default):
        started = perf_counter_ns()
        try:
            _check()
            with _hold_payload(None, payload_size):
                with self._connection(handle) as db:
                    row = db.execute("SELECT payload FROM jobs WHERE id=? AND length(payload)=?",
                                     (handle.request_id, payload_size)).fetchone()
                    if row is None:
                        raise ValueError("Request changed during execution.")
                return self._continue(handle, token, started, steps, row[0], runners, default)
        except (AttemptSuperseded, sqlite3.Error):
            # A failed SQLite acknowledgement requires inspection of the durable state.
            raise
        except BaseException as error:
            context = _active.get()
            if isinstance(error, CancelledError) or (isinstance(error, TimeoutError) and
                                                    context is not None and context.remaining == 0):
                state = "cancelled"
            elif isinstance(error, (ConnectionError, TimeoutError)):
                state = "unknown"
            else:
                state = "failed"
            with self._connection(handle, commit="finish") as db:
                if token is None:
                    # Dispatch may have committed. Never overwrite an observed external state.
                    detail = str(error) if state == "unknown" else f"{type(error).__name__}: {error}"
                    db.execute("UPDATE jobs SET status=?,error=? WHERE id=? AND status='running'",
                               (state, detail, handle.request_id))
                else:
                    _record(db, handle.request_id, token, started, state)
            raise

    def _continue(self, handle, token, started, steps, payload, runners, default):
        from .remote import SchedulerAdapter
        key = handle.request_id
        with _phase("executor_local"):
            if token is not None:
                with _phase("executor_verify"), self._connection(handle) as db:
                    db.execute("BEGIN")
                    report, sizes = _observe(db, key, None)
                    if report.state != "running" or not report.attempts or report.attempts[-1].attempt_id != token:
                        raise AttemptSuperseded("Local attempt is no longer active.")
                prefix = report.completed_steps
            else:
                manifest = self.manifest(handle)
                prefix = len(manifest)
                if prefix >= len(steps) or [r[0] for r in manifest] != [s["step_id"] for s in steps[:prefix]]:
                    raise ValueError("Inconsistent output prefix.")
                sizes = {}
                for name, _, size in manifest:
                    _check()
                    with _hold_payload(None, size):
                        self.read(handle, name, max_bytes=size)
                    sizes[name] = size
            # Completed steps need no live implementation after a restart.
            def lookup(step):
                return runners[step["executor"] or default, step["operation"], step["version"]]

            if token is not None:
                selected = [lookup(step) for step in steps[prefix:]]
                if any(isinstance(fn, SchedulerAdapter) or not callable(fn) for fn in selected):
                    raise ValueError("Retryable runs require direct, replay-safe implementations.")
            if (metrics := _counters()) is not None:
                metrics.reused_steps += prefix
            for index in range(prefix, len(steps)):
                step = steps[index]
                _check()
                with _phase("executor_step"), _hold_payload(None, sum(sizes[n] for n in step["after"])):
                    inputs = tuple(self.read(handle, name, max_bytes=sizes[name]) for name in step["after"])
                    runner = selected[index-prefix] if token is not None else lookup(step)
                    _check()
                    if isinstance(runner, SchedulerAdapter):
                        return self._dispatch(handle, step, default, index == len(steps)-1, runner, payload, inputs)
                    output = runner(payload, inputs)
                    _check()
                    del inputs
                    if type(output) is not bytes:
                        raise TypeError("Runner must return immutable bytes.")
                    state = "completed" if index == len(steps) - 1 else "running"
                    with _hold_payload(None, len(output)), self._connection(handle, commit="step") as db:
                        _check()
                        _record(db, key, token, started, state, output=(step["step_id"], output))
                    sizes[step["step_id"]] = len(output)
                    if (metrics := _counters()) is not None:
                        metrics.executed_steps += 1
                        metrics.written_bytes += len(output)
                    del output
            return True
