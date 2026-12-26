"""Canonical project JSON emitted in order, without a document-sized object tree."""

from base64 import b64encode
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from itertools import chain
from pathlib import Path
import stat
from types import GeneratorType

from .. import platform_storage
from ..commands import _SingleEdit
from ..commands.checkpoint import _canonical, _pack, _pack_receipt, _pack_task, _single_wire
from ..project import ProjectConflict
from ..resources.storage import _admit
from ..revisions import Snapshot
from ..runtime.diagnostics import _phase, _counters
from ..transport.disk import _checkpoint, _task_io
from ..transport.memory import _allocation, _hold_payload
from .json_codec import _digest, _ref, _run, _snapshot, _version
from .storage import CheckpointConflict, _destination, _staging


@contextmanager
def workspace():
    """Output buffering, encoding and checksum/readback scratch share one grant."""
    task = _allocation.get()
    window = 65536 if task is None else min(65536, max(4, task.available // 3))
    with _hold_payload(None, 3 * window):
        _checkpoint()
        yield window


def budget_for(app):
    job = _task_io.get()
    if app.storage_budget is not None or job is None:
        return app.storage_budget
    return job.storage_budget


def stamp(store):
    return ({key: history[-1].revision.number for key, history in store._states.items()},
            len(store.revisions._revisions), len(store.provenance._runs))


def publication_check(app):
    """Reject an edit made by a cooperative callback during a multi-pass save."""
    store = app.store
    start = stamp(store), len(app.commands._events), len(app._plan_events)

    def validate(*, cooperative=True):
        if cooperative:
            _checkpoint()
        if app.store is not store or start != (stamp(store), len(app.commands._events), len(app._plan_events)):
            raise ProjectConflict("Session changed during serialization.")
    return validate


def _json(value, window):
    """Stream large leaves and lazy arrays. Small ordinary records use the C encoder."""
    if type(value) is bytes:
        yield b'"'
        step = window // 4 * 3  # padding belongs only to the last group
        view = memoryview(value)
        for pos in range(0, len(view), step):
            yield b64encode(view[pos:pos + step])
        yield b'"'
    elif type(value) is str and len(value) > window // 12:
        yield b'"'
        step = max(1, window // 12)
        for pos in range(0, len(value), step):
            yield _canonical(value[pos:pos + step])[1:-1]
        yield b'"'
    elif type(value) is dict:
        yield b'{'
        for i, key in enumerate(sorted(value)):
            if i:
                yield b','
            yield _canonical(key) + b':'
            yield from _json(value[key], window)
        yield b'}'
    elif type(value) in (tuple, list, GeneratorType):
        yield from rows(value, window, nested=True)
    else:
        yield _canonical(value)


def rows(records, window, *, nested=False):
    yield b'['
    for i, record in enumerate(records):
        if i:
            yield b','
        if not nested:
            try:
                encoded = _canonical(record)
            except TypeError:
                # A deferred binary value or generator requires the streaming encoder.
                pass
            else:
                yield encoded
                continue
        yield from _json(record, window)
    yield b']'


def tasks(records, window):
    yield b'['
    for i, task in enumerate(records):
        if i:
            yield b','
        row = _pack_task(task)
        if len(task.error) > window // 12 or len(task.dependencies) > 32:
            yield from _json(row, window)
        else:
            yield _canonical(row)
    yield b']'


def _revisions(history, deduplicate, window):
    for index, rev in enumerate(history._revisions.values()):
        data = rev.snapshot
        if deduplicate and type(data) is Snapshot:
            first = history._inline[data.fingerprint]
            ordinal = history._ordinal[first.ref]
        else:
            ordinal = index
        if ordinal == index:
            snapshot = _snapshot(data, window)
        else:
            snapshot = {"schema": [data.schema.type_id, data.schema.version],
                        "reuse": ordinal, "fingerprint": _digest(data.fingerprint)}
        parents = (_ref(r) for r in rev.parents)
        yield {"ref": _ref(rev.ref), "snapshot": snapshot,
               "parents": list(parents) if len(rev.parents) <= 32 else parents}


def _states(store):
    for history in store._states.values():
        for state in history:
            refs = (_ref(r) for r in chain.from_iterable(state._pages))
            yield {"project": state.revision.project_id, "number": state.revision.number,
                   "refs": list(refs) if not state._pages or len(state._pages[0]) <= 32 else refs}


def _receipts(app, compact, window):
    for event in app.commands._events:
        entry = app.commands._accepted[event.command_id]
        if compact and type(entry) is _SingleEdit:
            raw = _single_wire(entry.before, entry.item.ref)
        else:
            request, _ = app.commands._receipt(event.command_id)
            raw = _pack_receipt(request, compact, window)
        row = [event.command_id, raw, _pack(event.after)]
        if raw[0] == "action" and app.commands._action_runs:
            run = app.commands._action_runs.get(event.command_id)
            row.append(None if run is None else _pack((run.namespace, run.run_id)))
        yield row


def _cooperative(parts, window):
    pending = 0
    for part in parts:
        pending += len(part)
        if pending >= window:
            _checkpoint()
            pending = 0
        yield part
    _checkpoint()


class Session:
    """The project checksum precedes the arrays in all existing session versions."""

    def __init__(self, app, history, window, compact, deduplicate):
        self.app, self.history, self.window = app, history, window
        self.compact = compact or deduplicate
        self.deduplicate = deduplicate
        store = app.store
        self.version = _version(store.revisions._revisions.values(), store.provenance._runs.values(),
                                store.namespace, deduplicate)
        self.format = (2 if self.compact else 1) + (2 if app._plan_events else 0)
        if app.commands._action_runs:
            self.format += 4
        self.project_size = 0
        checksum = sha256(b'{')
        for part in _cooperative(self._project(), window):
            checksum.update(part)
            self.project_size += len(part)
        self.checksum = checksum.hexdigest().encode("ascii")

    def _project(self):
        store, window = self.app.store, self.window
        yield b'"revisions":'
        yield from rows(_revisions(store.revisions, self.deduplicate, window), window)
        yield b',"runs":'
        yield from rows((_run(run, self.version, window) for run in store.provenance._runs.values()), window)
        yield b',"states":'
        yield from rows(_states(store), window)
        if self.version >= 6:
            ids = [store.namespace.value, store.storage_id.value] if store.namespace else None
            yield b',"store":' + _canonical(ids)
        yield b',"version":' + _canonical(self.version) + b'}'

    def _body(self, measuring):
        yield b'{"format":' + _canonical(self.format)
        if self.app._plan_events:
            yield b',"plans":'
            yield from rows(self.app._plan_events, self.window, nested=True)
        yield b',"project":{"checksum":"' + self.checksum + b'",'
        if not measuring:
            yield from self._project()
        yield b',"receipts":'
        yield from rows(_receipts(self.app, self.compact, self.window), self.window)
        yield b',"tasks":'
        yield from tasks(self.history, self.window)
        yield b'}'

    def parts(self, measuring=False):
        yield b'{"body":'
        checksum = sha256()
        for part in _cooperative(self._body(measuring), self.window):
            if not measuring:
                checksum.update(part)
            yield part
        yield b',"sha256":"' + checksum.hexdigest().encode("ascii") + b'"}'

    def measure(self):
        # The checksum pass already counted the project. Count the rest only for admission.
        return self.project_size + sum(map(len, self.parts(measuring=True)))


def stage(path, parts, window, *, expected, sync_directory, validate, previous=None, verify=False,
          publish=None):
    """Write and hash the same byte stream, enforcing an exact disk reservation if supplied."""
    size = 0
    digest = sha256(bytes.fromhex(previous) if previous is not None else b"")
    commit = None if publish is None else lambda src, dst: publish(src, dst, digest.hexdigest())
    with _staging(path, sync_directory, buffering=window, publish=commit) as output:
        write = output.write
        for part in parts:
            size += len(part)
            if expected is not None and size > expected:
                raise ProjectConflict("Session exceeded the measured size.")
            if write(part) != len(part):
                raise OSError("Incomplete project write.")
            digest.update(part)
        if expected is not None and size != expected:
            raise ProjectConflict("Session size changed during serialization.")
        platform_storage.sync_file(output)
        if verify:
            output.seek(0)
            check = sha256()
            while block := output.read(window):
                _checkpoint()
                check.update(block)
            if check.digest() != digest.digest():
                raise OSError("Staged checkpoint failed readback.")
        validate()
    return size, digest.hexdigest()


def session_bytes(app, history, compact, deduplicate):
    """Only the bytes API needs room for the entire return value."""
    validate = publication_check(app)
    with workspace() as window:
        session = Session(app, history, window, compact, deduplicate)
        size = session.measure() if _allocation.get() is not None else None
    with _hold_payload(None, size or 0), workspace() as window, BytesIO() as output:
        # After admitting the result there may be less room for block encoding.
        session.window = window
        for part in session.parts():
            if size is not None and output.tell() + len(part) > size:
                raise ProjectConflict("Checkpoint exceeded the measured size.")
            output.write(part)
        validate()
        return output.getvalue()


def _check_destination(path, expected, overwrite, window):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if expected is not None and not overwrite:
            raise CheckpointConflict(path, "missing", expected) from None
        return
    if not stat.S_ISREG(info.st_mode):
        raise CheckpointConflict(path, "not_regular", expected)
    if overwrite:
        return
    if expected is None:
        raise CheckpointConflict(path, "exists", None)
    digest = sha256()
    with path.open("rb", buffering=0) as previous:
        while chunk := previous.read(window):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise CheckpointConflict(path, "changed", expected)


def save_file(app, path, history, compact, deduplicate, sync_directory, overwrite, *, closed):
    if type(overwrite) is not bool:
        raise TypeError("Expected a boolean overwrite flag.")
    path = _destination(path)
    if path.name.casefold() == platform_storage.JOURNAL_LOCK:
        raise ValueError("Reserved storage lock name.")
    with app.lifecycle._snapshot_guard(closed):
        expected = app._checkpoint_versions.get(path)
    budget = budget_for(app)
    validate = publication_check(app)

    def publish(source, target, digest):
        # Only the final compare and replace need the directory lock. No user
        # callbacks inside. Remember the replacement even if directory sync fails.
        with platform_storage.journal_lock(target.parent, timeout=app.storage_timeout):
            _check_destination(target, expected, overwrite, window)
            with app.lifecycle._snapshot_guard(closed):
                validate(cooperative=False)
                platform_storage.replace(source, target)
                app._checkpoint_versions[target] = digest

    with workspace() as window:
        with _phase("checkpoint"):
            session = Session(app, history, window, compact, deduplicate)
            size = None if budget is None else session.measure()
            metrics = _counters()
        with _phase("checkpoint_write"), _admit(budget, Path(path).parent, size):
            written, _ = stage(path, session.parts(), window, expected=size, sync_directory=sync_directory,
                               validate=validate, verify=True, publish=publish)
            if metrics is not None:
                metrics.serialized_bytes += written
                counters = _counters()
                counters.written_bytes += written
                counters.verified_bytes += written
