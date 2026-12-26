"""Bounded reader for the canonical JSON emitted by the session and journal writers."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from ..commands.checkpoint import _restore_plans, _restore_receipts, _read_task, _session_layout, _unpack_tasks
from ..project import ProjectStore
from ..runtime.diagnostics import _counters, _phase
from ..transport.disk import _checkpoint
from ..transport.memory import _allocation, _hold_payload
from .inline import Record
from .json_codec import _read_revisions, _read_run, _read_states, _store_ids, _unique_fields


def _invalid_number(_):
    raise ValueError("Non-finite checkpoint number.")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_fields, parse_constant=_invalid_number)


class _Reader:
    """The writers escape non-ASCII text. One input character is exactly one hashed byte."""
    def __init__(self, source, capacity, previous=None):
        self.source = source
        self.history = None
        self.capacity = capacity
        self.buffer = ""
        self.pos = self.hashed = 0
        self.hashes = []
        self.eof = False
        self.digest = sha256(bytes.fromhex(previous) if previous is not None else b"")
        self.metrics = _counters()

    def _hash_consumed(self):
        if self.hashes and self.pos > self.hashed:
            data = self.buffer[self.hashed:self.pos].encode("ascii")
            for digest in self.hashes:
                digest.update(data)
        self.hashed = self.pos

    def begin(self, initial=b""):
        self._hash_consumed()
        self.hashes.append(sha256(initial))

    def checksum(self):
        self._hash_consumed()
        return self.hashes.pop().hexdigest()

    def offset(self):
        return self.source.tell() - len(self.buffer) + self.pos

    def fill(self):
        _checkpoint()
        self._hash_consumed()
        self.buffer = self.buffer[self.pos:]
        self.pos = self.hashed = 0
        if len(self.buffer) >= self.capacity:
            raise ValueError("JSON token exceeds the fixed input window.")
        data = self.source.read(self.capacity - len(self.buffer))
        self.eof = not data
        self.digest.update(data)
        self.buffer += data.decode("ascii")

    def locate(self, marker):
        # Only a lookahead hint. The main pass validates the field at its true position.
        while True:
            match = marker.search(self.buffer, self.pos)
            if match:
                self.pos = match.start() + 2
                return
            if self.eof:
                raise ValueError("Missing canonical journal field.")
            self.pos = max(0, len(self.buffer) - 32)
            self.fill()

    def take(self, token):
        while len(self.buffer) - self.pos < len(token) and not self.eof:
            self.fill()
        if not self.buffer.startswith(token, self.pos):
            return False
        self.pos += len(token)
        return True

    def expect(self, token):
        if not self.take(token):
            raise ValueError("Invalid canonical session layout.")

    def value(self, *, record=None, revision=False):
        # Try the fast decoder first. Refill at most once before parsing a row
        # incrementally, even for an arbitrarily large nested snapshot.
        while True:
            try:
                value, end = _DECODER.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                # A numeric token may be split just before a decimal or exponent.
                if (end < len(self.buffer) and self.buffer[end] in ',:]}' or self.eof):
                    self.pos = end
                    return value
                del value
            if self.pos == 0 and len(self.buffer) >= self.capacity:
                return (record or Record(self)).value(revision)
            self.fill()

    def rows(self, *, revision=False):
        self.expect("[")
        if self.take("]"):
            return
        while True:
            yield self.value(revision=revision)
            if self.take("]"):
                return
            self.expect(",")

    def finish(self):
        if not self.eof and self.pos == len(self.buffer):
            self.fill()
        if self.pos != len(self.buffer) or not self.eof or self.hashes:
            raise ValueError("Unexpected trailing journal data.")
        _checkpoint()
        if self.metrics is not None:
            self.metrics.verified_bytes += self.source.tell()
        return self.digest.hexdigest()


@contextmanager
def _reader(source, previous=None):
    capacity = min(65536, max(64, source.seek(0, 2) + 1))
    source.seek(0)
    allocation = _allocation.get()
    if allocation is not None:
        capacity = min(capacity, allocation.available // 6)
        if capacity < 64:
            raise MemoryError("Streaming recovery needs at least 384 bytes of working memory.")
    # Input bytes, text, hashing, split tokens, base64 conversion and decoded block.
    with _hold_payload(None, 6 * capacity):
        yield _Reader(source, capacity, previous)


_PROJECT_TAIL = re.compile(r'\],(?:"store":|"version":[1-7]\},"receipts":)')
_CREATED = re.compile(r'\],"created":\[')


def _metadata(reader):
    named = reader.take('"store":')
    ids = _store_ids(reader.value()) if named else (None, None)
    if named:
        reader.expect(",")
    reader.expect('"version":')
    version = reader.value()
    if type(version) is not int or not 1 <= version <= 8 or named != (version >= 6):
        raise ValueError("Invalid project metadata.")
    return version, ids


def _project(reader, metadata, inline_limit, store):
    version, _ = metadata
    store.revisions.set_inline_limit(inline_limit)
    reader.history = store.revisions
    reader.expect('{"checksum":')
    checksum = reader.value()
    reader.expect(",")
    reader.begin(b"{")
    reader.expect('"revisions":')
    for revision in _read_revisions(reader.rows(revision=True), version):
        store.revisions.append(revision)
    reader.expect(',"runs":')
    for row in reader.rows():
        store.provenance.append(_read_run(row, version))
    reader.expect(',"states":')
    for state in _read_states(reader.rows(), version, store.revisions):
        # _read_states already resolved every reference in this exact history.
        store._restore_state(state, resolved=True)
    reader.expect(",")
    if _metadata(reader) != metadata:
        raise ValueError("Inconsistent project metadata.")
    reader.expect("}")
    if reader.checksum() != checksum:
        raise ValueError("State checksum mismatch.")
    return store


def open_stream(application, path, *, inline_limit=None, **options):
    """Build privately. The owner verifies external bytes after the last journal delta."""
    app = None
    stream = path if isinstance(path, BytesIO) else Path(path).open("rb", buffering=0)
    with _phase("checkpoint_stream"), stream as source:
        try:
            # Version and namespace follow the state arrays in the existing format.
            with _reader(source) as look:
                look.locate(_PROJECT_TAIL)
                metadata = _metadata(look)
            del look
            with _reader(source) as reader:
                reader.expect('{"body":')
                reader.begin()
                reader.expect('{"format":')
                version = reader.value()
                plans = None
                if _session_layout(version)[1]:
                    reader.expect(',"plans":')
                    plans = list(reader.rows())
                reader.expect(',"project":')
                namespace, storage_id = metadata[1]
                store = ProjectStore(namespace=namespace, storage_id=storage_id)
                if options.get("history_host") is not None:
                    # Charge each restored row before reading the rest of the checkpoint.
                    app = application(store, **options)
                _project(reader, metadata, inline_limit, store)
                if app is None:
                    app = application(store, **options)
                reader.expect(',"receipts":')
                _restore_receipts(app, reader.rows(), version)
                reader.expect(',"tasks":')
                app.task_history = _unpack_tasks(reader.rows())
                reader.expect("}")
                checksum = reader.checksum()
                reader.expect(',"sha256":')
                if checksum != reader.value():
                    raise ValueError("Invalid application checkpoint.")
                reader.expect("}")
                chain = reader.finish()
                if plans is not None:
                    _restore_plans(app, plans)
                return app, chain
        except BaseException as error:
            if app is not None:
                app.close()
            if isinstance(error, (KeyError, AttributeError, IndexError, TypeError)):
                raise ValueError("Invalid checkpoint record.") from error
            raise


def replay_stream(app, path, previous, tasks):
    from .journal import _replay_commands
    with _phase("journal_stream"), path.open("rb", buffering=0) as source:
        # Deltas place project creation after the command list.
        with _reader(source) as look:
            look.locate(_CREATED)
            look.expect('"created":')
            created = tuple(look.rows())
        del look
        for key in created:
            app.store.create(key)
        with _reader(source, previous) as reader:
            reader.history = app.store.revisions
            reader.expect('{"commands":')
            last = _replay_commands(app, reader.rows(), verify_external=False)
            reader.expect(',"created":')
            if tuple(reader.rows()) != created:
                raise ValueError("Inconsistent created projects.")
            if reader.take(',"plan":'):
                from ..workflow.plan_log import restore_event
                restore_event(app, reader.value(), last_command=last)
            reader.expect(',"tasks":')
            if reader.take('{"format":1,"prefix":'):
                prefix = reader.value()
                if type(prefix) is not int or not 0 <= prefix <= len(tasks):
                    raise ValueError("Invalid task prefix.")
                reader.expect(',"tail":')
                del tasks[prefix:]
                tasks.extend(map(_read_task, reader.rows()))
                reader.expect("}")
            elif not reader.take("null"):
                tasks.clear()
                tasks.extend(map(_read_task, reader.rows()))
            reader.expect("}")
            return reader.finish()
