"""Local session journal. One owner per live Application, serialized disk writers."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import errno
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from .. import platform_storage
from ..commands.checkpoint import _canonical, _pack, _unpack, _pack_tasks, _task_history, _unpack_tasks
from ..identity.keys import _check_identifier
from ..identity import ProjectRevision
from ..lifecycle import ScopeClosed
from ..platform_storage import JOURNAL_LOCK, journal_lock as _exclusive
from ..project import ProjectChange, ProjectConflict
from ..revisions import ExternalSnapshot, Snapshot
from ..runtime.diagnostics import _phase, _counters
from ..transport import FileResolver, _copy_verified
from ..transport.disk import _checkpoint
from ..transport.memory import _hold_payload
from .json_codec import _unique_fields
from .state import _external_refs, _verify_external
from .storage import DirectorySyncError, _destination, _write_atomic
from . import writing
from .writing import stamp as _stamp


_EXTERNAL = "external-v1"


@dataclass(frozen=True, slots=True)
class JournalWrite:
    commands: int
    serialized_bytes: int
    written_bytes: int


@dataclass(frozen=True, slots=True)
class JournalVerification:
    position: str
    segments: int
    verified_bytes: int
    external_objects: int = 0
    external_bytes: int = 0
    catalog_id: str | None = None
    arrays: int = 0


class JournalPositionConflict(ProjectConflict):
    """The owner requested a different committed generation."""


class PendingProjectEdits(ProjectConflict):
    """The host must resolve outstanding session edits before using this view."""


class JournalInvalid(ValueError):
    """The selected session could not be verified and replayed in full."""


class JournalCommitUnknown(OSError):
    """Reopen before retrying. An unknown acknowledgement is not proof of failure."""
    def __init__(self, command_id, *, operation="apply", position=None, cause=None):
        self.command_id = command_id
        self.operation = operation
        self.position = position
        self.preview_retry = None
        super().__init__("Journal acknowledgement lost. Reopen to check the durable state.")
        if cause is not None:
            self.errno = cause.errno


@dataclass(frozen=True, slots=True)
class JournalReceipt:
    command_id: str
    revision: ProjectRevision


def _output_key(handle, step_id):
    from ..runtime.remote import ExecutionHandle
    if type(handle) is not ExecutionHandle:
        raise TypeError("Expected an execution handle.")
    _check_identifier(step_id, "Step ID")
    key = _canonical([handle.resource_id, handle.request_id, step_id])
    return "sc.output.v1." + sha256(key).hexdigest()


def _authorize_output(authorize, handle, step_id):
    from ..runtime.context import _active
    context = _active.get()
    if context is not None:
        context.checkpoint()
    if authorize(handle, step_id) is not True:
        raise PermissionError("Executor output unavailable.")
    if context is not None:
        context.checkpoint()


def _head(generation, count, digest, linked_from=None):
    # A v1 writer can replay an action delta but would drop its run on compaction.
    # Keep the transition index so older, already issued positions stay valid.
    body = ([1, generation, count, digest] if linked_from is None else
            [2, generation, count, digest, linked_from])
    return _canonical([body, sha256(_canonical(body)).hexdigest()])


def _read_head(root):
    # Both versions fit a fixed bound, including the v2 transition counter.
    # Never allocate in proportion to the size of a damaged file.
    with (root / "HEAD").open("rb") as stream:
        return stream.read(257)


def _parse_head(raw):
    return _parse_marker(raw)[:3]


def _parse_marker(raw):
    if len(raw) > 256:
        raise JournalInvalid("Oversized journal HEAD.")
    try:
        (version, generation, count, digest, *extra), checksum = json.loads(raw)
        linked_from = extra[0] if extra else None
        if (type(count) is int and count >= 0
                and (version == 1 and not extra or version == 2 and len(extra) == 1
                     and type(linked_from) is int and 1 <= linked_from <= count)
                and re.fullmatch("[0-9a-f]{32}", generation) and re.fullmatch("[0-9a-f]{64}", digest)
                and raw == _head(generation, count, digest, linked_from)):
            return generation, count, digest, linked_from
    except (ValueError, TypeError):
        pass
    raise JournalInvalid("Invalid journal HEAD.")


def _chain(previous, data):
    digest = sha256(bytes.fromhex(previous))
    digest.update(data)
    return digest.hexdigest()


def _path(root, generation, number):
    return root / (f"{generation}.{number}.delta" if number else f"{generation}.base")


def _cleanup(root, generation, count, index=None):
    """A failed cleanup cannot invalidate a verified commit or prevent reading it."""
    from .catalog_segments import obsolete
    try:
        synced = False
        for path in root.iterdir():
            match = re.fullmatch(r"([0-9a-f]{32})\.(?:base|([1-9][0-9]*)\.delta)", path.name)
            if (path.name.startswith(".sc-tmp-") or obsolete(path.name, index) or
                    match and (match[1] != generation or int(match[2] or 0) > count)):
                # A previous owner may have lost the directory-sync acknowledgement.
                if not synced:
                    platform_storage.sync_directory(root)
                    synced = True
                path.unlink(missing_ok=True)
        if synced:
            platform_storage.sync_directory(root)
        return True
    except OSError:
        if (metrics := _counters()) is not None:
            metrics.cleanup_deferred += 1
        return False


def _read_segment(path, previous, *, destination=None):
    """Stream the existing chain encoding. Never materialize a second checkpoint."""
    from contextlib import nullcontext
    from ..runtime.context import _active
    ctx = _active.get()
    chunk = min(65536, max(1, path.stat().st_size))
    if ctx is not None and ctx.memory_available is not None:
        chunk = min(chunk, max(1, ctx.memory_available))
    digest = sha256(bytes.fromhex(previous) if previous is not None else b"")
    total = 0
    with _hold_payload(None, chunk), path.open("rb", buffering=0) as source, (
        nullcontext() if destination is None else destination.open("xb", buffering=0)
    ) as output:
        buffer = memoryview(bytearray(chunk))
        while True:
            if ctx is not None:
                ctx.checkpoint()
            n = source.readinto(buffer)
            if not n:
                break
            digest.update(buffer[:n])
            if output is not None and output.write(buffer[:n]) != n:
                raise OSError("Incomplete backup segment.")
            total += n
        if output is not None:
            platform_storage.sync_file(output)
    return digest.hexdigest(), total


def _verify_chain(root, head, *, destination=None, required_prefix=None, positions=None):
    generation, count, expected, linked_from = _parse_marker(head)
    previous, total = None, 0
    prefix_found = required_prefix is None
    for number in range(count + 1):
        source = _path(root, generation, number)
        target = None if destination is None else destination / source.name
        previous, size = _read_segment(source, previous, destination=target)
        total += size
        if positions is not None or not prefix_found:
            boundary = linked_from if linked_from is not None and number >= linked_from else None
            position = sha256(_head(generation, number, previous, boundary)).hexdigest()
            if positions is not None:
                positions.add(position)
            prefix_found = prefix_found or position == required_prefix
    if previous != expected:
        raise ValueError("Journal chain checksum mismatch.")
    if not prefix_found:
        raise JournalPositionConflict("The preview's original journal position is unavailable.")
    if (metrics := _counters()) is not None:
        metrics.verified_bytes += total
    return JournalVerification(sha256(head).hexdigest(), count + 1, total)


def _copy_external(directory, resolver, refs):
    directory.mkdir()
    for ref in refs:
        _checkpoint()
        path = directory / ref.fingerprint.sha256
        with path.open("xb", buffering=0) as target:
            def write(data):
                if target.write(data) != len(data):
                    raise OSError("Incomplete external backup.")
            _copy_verified(resolver, ref, write)
            platform_storage.sync_file(target)
        if _read_segment(path, None) != (ref.fingerprint.sha256, ref.size):
            raise OSError("External backup failed readback.")
        if (metrics := _counters()) is not None:
            metrics.verified_bytes += 2 * ref.size
    platform_storage.sync_directory(directory)


def _task_prefix(previous, tasks):
    if tasks == previous:
        return None
    prefix = 0
    for old, new in zip(previous, tasks):
        if old != new:
            break
        prefix += 1
    return prefix


def _delta(app, previous, cursor, history, prefix, pending, plan, window):
    heads, revisions, runs = previous
    current = _stamp(app.store)
    created = [key for key in current[0] if key not in heads]
    heads = {**heads, **dict.fromkeys(created, 0)}
    events = app.commands._events
    indices = range(cursor, len(events))
    for index in indices:
        event = events[index]
        request, state = app.commands._receipt(event.command_id)
        if heads[event.before.project_id] != event.before.number:
            raise ProjectConflict("Untracked project edit. Save a full base with compact().")
        heads[event.before.project_id] = state.revision.number
        action = app.commands._action_changes.get(event.command_id)
        change = request[1] if request[0] == "apply" else action
        if change is not None:
            revisions += len(change.revisions)
            runs += int(change.run is not None)
    if (heads, revisions, runs) != current:
        raise ProjectConflict("Untracked history. Save a full base with compact().")
    if not (created or indices or pending or prefix is not None or plan is not None):
        return None

    def records():
        for index in indices:
            key = events[index].command_id
            request, _ = app.commands._receipt(key)
            action = app.commands._action_changes.get(key)
            yield [key, _pack(request, window), _pack(action, window)]
        for key, request, action in pending:
            yield [key, _pack(request, window), _pack(action, window)]

    def parts():
        yield b'{"commands":'
        yield from writing.rows(records(), window)
        yield b',"created":'
        yield from writing.rows(created, window)
        if plan is not None:
            yield b',"plan":'
            yield from writing._json(plan, window)
        yield b',"tasks":'
        if prefix is None:
            yield b'null'
        elif not prefix:
            yield from writing.tasks(history, window)
        else:
            yield b'{"format":1,"prefix":' + _canonical(prefix) + b',"tail":'
            yield from writing.tasks(islice(history, prefix, None), window)
            yield b'}'
        yield b'}'

    return lambda: writing._cooperative(parts(), window)


def _replay(app, data, tasks):
    """Apply validated edits to a private session without invoking live handlers."""
    body = json.loads(data, object_pairs_hook=_unique_fields)
    if (set(body) - {"plan"} != {"created", "commands", "tasks"} or type(body["created"]) is not list
            or type(body["commands"]) is not list):
        raise ValueError("Invalid journal delta.")
    for key in body["created"]:
        app.store.create(key)
    last = _replay_commands(app, body["commands"])
    update = body["tasks"]
    if type(update) is dict:
        if (set(update) != {"format", "prefix", "tail"}
                or type(update["format"]) is not int or update["format"] != 1
                or type(update["prefix"]) is not int
                or not 0 <= update["prefix"] <= len(tasks) or type(update["tail"]) is not list):
            raise ValueError("Invalid task history delta.")
        tasks[update["prefix"]:] = update["tail"]
    elif type(update) is list:
        tasks[:] = update
    elif update is not None:
        raise ValueError("Invalid task history.")
    if "plan" in body:
        from ..workflow.plan_log import restore_event
        restore_event(app, body["plan"], last_command=last)


def _replay_commands(app, records, *, verify_external=True):
    session = app.commands
    command_id = None
    for command_id, raw, action in records:
        _check_identifier(command_id, "Command ID")
        request = _unpack(raw)
        if type(request) is not tuple or command_id in session._accepted:
            raise ValueError("Invalid or duplicate journal command.")
        kind = request[0]
        if kind != "action" and action is not None:
            raise ValueError("Unexpected action data.")
        if kind == "apply" and len(request) == 2:
            change = request[1]
        elif kind == "action" and len(request) == 4:
            _check_identifier(request[1], "Action ID")
            change = _unpack(action)
            if change.expected != request[2] or (request[3] is not None and type(request[3]) is not Snapshot):
                raise ValueError("Mismatched action data.")
        elif kind in ("undo", "redo") and len(request) == 2:
            change = session._navigation_change(kind, request[1])
        else:
            raise ValueError("Unknown journal command.")
        if type(change) is not ProjectChange:
            raise ValueError("Expected a journal edit.")
        for revision in change.revisions:
            if verify_external and isinstance(revision.snapshot, ExternalSnapshot):
                if app.runtime.resolver is None:
                    raise ValueError("Restoring external snapshots requires a resolver.")
                app.runtime.resolver.verify(revision.snapshot.content)
        before = app.store.get(change.expected)
        state = app.store._apply(change, action_parameter=request[3] if kind == "action" else None)
        session._record(command_id, request, before, state, action_run=change.run if kind == "action" else None)
    return command_id


class SessionJournal:
    """A compact checkpoint and immutable command batches published through HEAD."""

    def __init__(self, root, app, head, *, owns_app=False):
        self._root = root
        self._app = app
        self._owns_app = owns_app
        self._projects = None
        self._uncertain = False
        self._closed = False
        self._cleanup_pending = False
        self._embedded = None
        self._catalog_limit = None
        self._catalog_skips = self._catalog_appends = self._catalog_writes = 0
        self._catalog_encoded_manifests = self._catalog_encoded_arrays = self._catalog_reused_bytes = 0
        self._catalog_written_bytes = 0
        self._saved(head, app.task_history)

    @property
    def app(self):
        return self._app

    @property
    def closed(self):
        return self._closed or self.app.lifecycle.closed

    def close(self):
        """Close a restored application. A supplied application remains with its owner."""
        if self._owns_app:
            self.app.close()
        with self.app.lifecycle._lock:
            self._closed = True
        if self._projects is not None:
            self._projects.close()

    def project(self, project_id, *, bookmark=None, read_only=False):
        """Bind a child view. Closing this view leaves the journal and its siblings open."""
        from ..sdk.projects import ProjectSession
        return ProjectSession(self, project_id, bookmark=bookmark, read_only=read_only)

    def _project_scope(self):
        with self.app.lifecycle._guard():
            self._require_open()
            if self._projects is None:
                self._projects = self.app.lifecycle.child()
            return self._projects.child()

    def _has_pending(self):
        return (self._cursor != len(self.app.commands._events)
                or self._plan_cursor != len(self.app._plan_events)
                or self._stamp != _stamp(self.app.store))

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def _require_open(self):
        if self.closed:
            raise ScopeClosed("Journal is closed.")

    @contextmanager
    def _locked(self, other_directory=None):
        self._require_open()
        directories = {self._root} if other_directory is None else {self._root, other_directory}
        with ExitStack() as locks:
            for directory in sorted(directories):
                locks.enter_context(_exclusive(directory, timeout=self.app.storage_timeout))
            self._require_open()
            yield

    def _publish(self, source, target):
        # A concurrent shutdown wins until this short replacement boundary.
        with self.app.lifecycle._guard():
            self._require_open()
            platform_storage.replace(source, target)

    @property
    def task_history(self):
        """Last persisted task snapshot, including changes since opening the journal."""
        return self._tasks

    @property
    def cleanup_pending(self):
        """A previous cleanup failed. The published generation remains usable."""
        return self._cleanup_pending

    @property
    def position(self):
        """Fingerprint of the last acknowledged HEAD on this handle."""
        return sha256(self._head).hexdigest()

    def _checked_head(self, *, verify_catalog=False):
        head = _read_head(self._root)
        if head != self._head:
            raise ProjectConflict("Journal changed. Reopen before continuing.")
        if self._embedded is not None:
            from .project_file import check_catalog
            if self.app.runtime.resolver is not self._embedded.catalog:
                raise ProjectConflict("The embedded array catalog was replaced.")
            check_catalog(self._root, self._embedded, verify=verify_catalog)
        return head

    def _committed_refs(self):
        # Revisions are append-only. Later in-memory edits have no receipt in this HEAD.
        revisions = self.app.store.revisions._revisions
        refs = tuple(_external_refs(islice(revisions.values(), self._stamp[1])))
        if refs and self.app.runtime.resolver is None:
            raise ValueError("External data requires a resolver.")
        return refs

    def _array_report(self, report):
        from ..data import ArrayCatalog
        from .project_file import _catalog_identity, _committed_arrays
        if not isinstance(self.app.runtime.resolver, ArrayCatalog):
            return report
        sources = _committed_arrays(self)
        return replace(report, catalog_id=_catalog_identity(sources), arrays=len(sources))

    def verify(self, *, cleanup=False, include_external=False):
        """Verify the committed chain under lock. Optionally retry deferred cleanup."""
        if type(cleanup) is not bool or type(include_external) is not bool:
            raise TypeError("Expected boolean verification options.")
        with _phase("journal_verify"), self._locked():
            # Never retire prior generations on the strength of the chain alone.
            include_external = include_external or (cleanup and self._embedded is not None)
            head = self._checked_head(verify_catalog=include_external)
            report = _verify_chain(self._root, head)
            if include_external:
                refs = self._committed_refs()
                if self._embedded is not None and self._embedded.catalog is self.app.runtime.resolver:
                    from .block_audit import verify_many
                    memory = self.app._history_memory
                    verify_many(self._embedded, refs, budget=memory.host.memory if memory else None)
                else:
                    for ref in refs:
                        _checkpoint()
                        self.app.runtime.resolver.verify(ref)
                total = sum(ref.size for ref in refs)
                if (metrics := _counters()) is not None:
                    metrics.verified_bytes += total
                report = self._array_report(replace(report, external_objects=len(refs), external_bytes=total))
            if cleanup:
                generation, count, _ = _parse_head(head)
                self._cleanup_pending = not _cleanup(self._root, generation, count, self._embedded)
            return report

    def backup(self, directory, *, storage_budget=None, include_external=False):
        """Publish a verified journal copy, optionally including all committed external data."""
        from ..resources.storage import _admit
        if type(include_external) is not bool:
            raise TypeError("Expected a boolean external backup flag.")
        target = _destination(directory)
        if target.is_relative_to(self._root):
            raise ValueError("A backup requires a separate directory.")
        if storage_budget is None:
            storage_budget = writing.budget_for(self.app)
        with _phase("journal_backup"), self._locked():
            head = self._checked_head(verify_catalog=include_external)
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            generation, count, _ = _parse_head(head)
            lengths = [_path(self._root, generation, i).stat().st_size for i in range(count + 1)]
            size = len(head) + sum(lengths)
            refs = self._committed_refs() if include_external else ()
            external_size = sum(ref.size for ref in refs)
            from .project_file import _plan_array_backup
            arrays = _plan_array_backup(self, head, lengths) if include_external else None
            size += arrays.size if arrays is not None else external_size
            _checkpoint()
            with _admit(storage_budget, target.parent, size), TemporaryDirectory(
                    dir=target.parent, prefix=".sc-backup-") as temp:
                staged = Path(temp)
                _verify_chain(self._root, head, destination=staged)
                report = _verify_chain(staged, head)
                if include_external:
                    if arrays is None:
                        _copy_external(staged / _EXTERNAL, self.app.runtime.resolver, refs)
                    else:
                        arrays.copy(staged, self.app.runtime.resolver)
                        report = replace(report, catalog_id=arrays.catalog_id, arrays=arrays.arrays)
                    report = replace(report, external_objects=len(refs), external_bytes=external_size)
                _write_atomic(staged / "HEAD", head, sync_directory=True, verify=True)
                if _read_head(staged) != head:
                    raise OSError("Backup HEAD failed readback.")
                if target.exists() or target.is_symlink():
                    raise FileExistsError(target)
                _checkpoint()
                self._require_open()
                try:
                    self._publish(staged, target)
                    platform_storage.sync_directory(target.parent)
                except OSError as error:
                    if (metrics := _counters()) is not None:
                        metrics.commit_unknown += 1
                    raise JournalCommitUnknown(None, operation="backup", position=report.position,
                                               cause=error) from error
                if (metrics := _counters()) is not None:
                    metrics.written_bytes += size
                return report

    def save_project_file(self, path, *, arrays=(), replace_id=None, storage_budget=None):
        """Pack the committed history and every external revision into one verified file."""
        from .project_file import save_project_file
        return save_project_file(self, path, arrays=arrays, replace_id=replace_id, storage_budget=storage_budget)

    def storage_stats(self):
        """Local counts for the whole journal. No directory walk or cursor construction."""
        self._require_clean_project(self.app.lifecycle)
        index = self._embedded
        memory = self.app.store.revisions._memory
        return dict(position=self.position, commands=self._cursor, revisions=self._stamp[1],
                    compact_receipts=self.app.commands._single_edits,
                    runs=self._stamp[2], segments=_parse_head(self._head)[1] + 1,
                    history_bytes=memory.size if memory is not None else None,
                    cursor_checkpoints=len(self.app.commands._prefixes),
                    catalog_bytes=index.start if index else 0, catalog_limit=self._catalog_limit,
                    catalog_format=("catalog-v2" if index.parts else "catalog-v1") if index else None,
                    catalog_segments=(len(index.parts) or 1) if index else 0,
                    catalog_written_bytes=self._catalog_written_bytes,
                    catalog_skips=self._catalog_skips, catalog_writes=self._catalog_writes,
                    catalog_appends=self._catalog_appends, catalog_ahead=self._catalog_dirty,
                    catalog_encoded_manifests=self._catalog_encoded_manifests,
                    catalog_encoded_arrays=self._catalog_encoded_arrays,
                    catalog_reused_bytes=self._catalog_reused_bytes)

    def repack_catalog(self, *, segmented):
        """Rebuild from committed revisions. Opt in to segmented storage or return to v1.

        The catalog changes independently of the project position. Reopen other
        handles after the switch. Portable files and backups continue to use v1.
        """
        from .project_file import sync_catalog
        if type(segmented) is not bool:
            raise TypeError("Expected a boolean segmented storage option.")
        with self.app.commands._write_guard(), self._locked():
            self._require_clean_project(self.app.lifecycle)
            if self._embedded is None:
                raise ValueError("This journal has no embedded catalog.")
            self._checked_head(verify_catalog=True)
            try:
                sync_catalog(self, (), writing.budget_for(self.app), repack=segmented)
            except DirectorySyncError as exc:
                self._uncertain = True
                raise JournalCommitUnknown(None, operation="catalog", position=self.position, cause=exc) from exc
            return self.storage_stats()

    def collect_unused_blocks(self, store=None, *, backups=(), keep=(), delete=False, expected_plan=None):
        """Plan or remove orphan chunks in an exclusively owned store. Include all backup roots."""
        from .collection import collect_unused_blocks
        return collect_unused_blocks(self, store, backups=backups, keep=keep, delete=delete,
                                     expected_plan=expected_plan)

    def resume_block_collection(self, plan, store=None, *, backups=(), keep=()):
        """Finish a saved collection after interruption. Revalidate every remaining identity."""
        from .collection import collect_unused_blocks
        if plan is None:
            raise TypeError("Expected a saved block collection plan.")
        return collect_unused_blocks(self, store, backups=backups, keep=keep, delete=True,
                                     expected_plan=None, resume=plan)

    def array_store(self):
        """Borrow the writable chunk store of a restored portable project."""
        self._require_open()
        if self._embedded is None:
            raise ValueError("This journal has no embedded block store.")
        return self._embedded.resolver._store

    def stage_array(self, ref, descriptor, manifest, *, semantics=None, grid=None):
        """Register local blocks for a subsequent revision. Only a journal command commits it."""
        from .project_file import stage_array
        return stage_array(self, ref, descriptor, manifest, semantics, grid)

    def _saved(self, head, tasks):
        self._head = head
        self._catalog_dirty = False
        self._plan_cursor = len(self.app._plan_events)
        self._cursor = len(self.app.commands._events)
        self._stamp = _stamp(self.app.store)
        self._tasks = tasks

    @classmethod
    def create(cls, directory, app, *, tasks=None):
        """Initialize an empty, dedicated local directory from a live session."""
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        journal = cls(root, app, None)
        journal.compact(tasks=tasks)
        return journal

    @classmethod
    def open(cls, directory, *, streaming=True, inline_limit=None, embedded=False,
             cleanup=True, expected_position=None, expected_catalog_id=None, catalog_limit=None, **options):
        """Verify and replay into a new Application. No extension code is executed."""
        if type(streaming) is not bool or not streaming and inline_limit is not None:
            raise ValueError("An inline history limit requires streaming recovery.")
        if type(embedded) is not bool or embedded and options.get("resolver") is not None:
            raise ValueError("Select either a resolver or embedded data.")
        if type(cleanup) is not bool:
            raise TypeError("Expected a boolean cleanup flag.")
        if expected_position is not None:
            _validate_position(expected_position)
        if expected_catalog_id is not None:
            _validate_position(expected_catalog_id)
        root = Path(directory).resolve()
        with _phase("journal_restore"), _exclusive(root, timeout=options.get("storage_timeout")):
            return cls._open_locked(root, streaming=streaming, inline_limit=inline_limit,
                                    embedded=embedded, cleanup=cleanup, expected_position=expected_position,
                                    expected_catalog_id=expected_catalog_id, catalog_limit=catalog_limit, **options)

    @classmethod
    def _open_locked(cls, root, *, streaming=True, inline_limit=None, embedded=False,
                     cleanup=False, expected_position=None, expected_catalog_id=None, catalog_limit=None, **options):
        """Caller owns the journal lock, including while tracing multiple GC roots."""
        from ..sdk import Application
        from .streaming import open_stream, replay_stream
        head = _read_head(root)
        generation, count, digest = _parse_head(head)
        if expected_position is not None and sha256(head).hexdigest() != expected_position:
            raise JournalPositionConflict("Unexpected journal position.")
        index = None
        from .project_file import has_catalog, embedded_catalog, _check_inventory
        from .catalog_io import check_limit
        check_limit(catalog_limit)
        if has_catalog(root):
            if not embedded:
                raise ValueError("Open a restored project with embedded=True.")
            index = embedded_catalog(root, options.get("storage_budget"), catalog_limit)
            options["resolver"] = index.catalog
        if embedded and index is None:
            folder = root / _EXTERNAL
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("Missing or invalid external backup directory.")
            for entry in folder.iterdir():
                _checkpoint()
                if entry.is_symlink() or not entry.is_file():
                    raise ValueError("Expected regular files in an external backup.")
            options["resolver"] = FileResolver(folder)
        path = _path(root, generation, 0)
        if streaming:
            app, chain = open_stream(Application, path, inline_limit=inline_limit, **options)
        else:
            base = path.read_bytes()
            chain = sha256(base).hexdigest()
            app = Application.from_checkpoint(base, **options)
            del base
        try:
            if count:
                tasks = list(app.task_history) if streaming else _pack_tasks(app.task_history)
                app.task_history = ()
            for number in range(1, count + 1):
                path = _path(root, generation, number)
                try:
                    if streaming:
                        chain = replay_stream(app, path, chain, tasks)
                    else:
                        data = path.read_bytes()
                        chain = _chain(chain, data)
                        _replay(app, data, tasks)
                except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid journal batch {number}.") from exc
            if chain != digest:
                raise ValueError("Journal chain checksum mismatch.")
            if app._plans:
                from ..workflow.plan_log import verify_receipts
                verify_receipts(app)
            if count:
                app.task_history = _task_history(tasks) if streaming else _unpack_tasks(tasks)
            if streaming:
                _verify_external(app, index)
            else:
                from .state import _verify_layouts
                _verify_layouts(app.store, app.runtime.resolver)
            if index is not None:
                _check_inventory(app, index, exact=False)
            _checkpoint()
            journal = cls(root, app, head, owns_app=True)
            journal._embedded = index
            journal._catalog_limit = catalog_limit
            if index is not None:
                journal._catalog_dirty = (len(index.catalog._sources) != index.declarations or
                                          len(index.catalog._locations) != len(index.manifests))
            if expected_catalog_id is not None:
                from .project_file import _catalog_identity, _committed_arrays
                if _catalog_identity(_committed_arrays(journal)) != expected_catalog_id:
                    raise JournalPositionConflict("Unexpected journal array catalog.")
            if cleanup:
                journal._cleanup_pending = not _cleanup(root, generation, count, journal._embedded)
            return journal
        except BaseException:
            app.close()
            raise

    def flush(self, *, tasks=None):
        """Publish the pending command batch. An unchanged session writes zero bytes."""
        return self._save(False, tasks)

    def compact(self, *, tasks=None, deduplicate=False):
        """Atomically replace all segments by a full checkpoint, preserving the history."""
        return self._save(True, tasks, deduplicate=deduplicate)

    def compact_with_preview_recovery(self, directory, *, tasks=None, deduplicate=False):
        """Upgrade legacy confirmations in a local directory before compacting the journal."""
        directory = Path(directory).resolve(strict=True)
        if directory == self._root:
            raise ValueError("Choose the application's recovery directory outside the journal files.")
        with self.app.commands._write_guard():
            return self._save(True, tasks, deduplicate=deduplicate, preview_recovery_directory=directory)

    def compact_if_smaller(self, *, deduplicate=False):
        """Only rewrite an already committed journal if the new generation saves bytes."""
        return self._save(True, None, deduplicate=deduplicate, only_if_smaller=True)

    def _require_current(self):
        with self._locked():
            self._checked_head()

    def _require_prefix(self, position):
        with self._locked():
            head = self._checked_head()
            if position != self.position:
                _verify_chain(self._root, head, required_prefix=position)

    def output_receipt(self, handle, step_id, *, authorize):
        """Query a durable acceptance without contacting the executor or rebuilding data."""
        self._require_open()
        command = _output_key(handle, step_id)
        session = self.app.commands
        with session._write_guard():
            self._require_current()
            with self.app.permissions._publication(lambda: _authorize_output(authorize, handle, step_id)):
                session._require_open()
                self._require_open()
                change = session.accepted_change(command)
                if change is None:
                    return None
                if any(event.command_id == command for event in session.events(self._cursor)):
                    raise ProjectConflict("The reserved output key has an unflushed local edit.")
                return JournalReceipt(command, change.expected.next())

    def accept_output(self, executor, handle, step_id, *, expected, build, authorize, tasks=None,
                      max_bytes=64 * 1024**2):
        """Deliver one completed output to a pinned project revision, at most once."""
        self._require_open()
        if type(expected) is not ProjectRevision or not callable(build) or not callable(authorize):
            raise TypeError("Expected a revision, a builder and an authorization predicate.")
        if type(max_bytes) is not int or not 0 <= max_bytes < 2**63:
            raise ValueError("Invalid delivery byte limit.")
        with _phase("journal_delivery"):
            authorize = self.app.permissions._pin(authorize)
            previous = self.output_receipt(handle, step_id, authorize=authorize)
            if previous is not None:
                if previous.revision != expected.next():
                    raise ProjectConflict("Output was accepted for another project revision.")
                if (metrics := _counters()) is not None:
                    metrics.receipt_replays += 1
                return previous
            if self.app.store.current(expected.project_id).revision != expected:
                raise ProjectConflict("Delivery targets a stale project revision.")
            command = _output_key(handle, step_id)
            with self.app.commands._write_guard():
                if executor.status(handle)[0] != "completed":
                    raise BlockingIOError("Executor has no completed job to deliver.")
                sizes = {name: size for name, _, size in executor.manifest(handle)}
                size = sizes[step_id]
                if size > max_bytes:
                    raise MemoryError("Executor output exceeds the delivery limit.")
                with _hold_payload(None, size):
                    data = executor.read(handle, step_id, max_bytes=size)
                    if len(data) != size:
                        raise ValueError("Output length changed.")
                    _authorize_output(authorize, handle, step_id)
                    change = build(data)
                    del data
                if type(change) is not ProjectChange or change.expected != expected:
                    raise ValueError("Builder must target the original project revision.")
            def validate():
                _authorize_output(authorize, handle, step_id)
                self.app.commands._require_open()

            state = self._apply(command, change, tasks, validate=validate)
            return JournalReceipt(command, state.revision)

    def apply(self, command_id, change, *, tasks=None):
        """Validate, persist and then expose a single command and any pending events."""
        return self._apply(command_id, change, tasks)

    def undo(self, command_id, expected, *, tasks=None):
        """Commit one selection undo with the original navigation receipt."""
        return self._navigate("undo", command_id, expected, tasks)

    def redo(self, command_id, expected, *, tasks=None):
        """Commit one selection redo with the original navigation receipt."""
        return self._navigate("redo", command_id, expected, tasks)

    def _navigate(self, direction, command_id, expected, tasks, *, scope=None):
        self._require_open()
        if type(expected) is not ProjectRevision:
            raise TypeError("Expected a project revision.")
        request = (direction, expected)
        session = self.app.commands
        previous = session._replay(command_id, request)
        if previous is not None:
            self.flush(tasks=tasks)
            return previous
        change = session._navigation_change(direction, expected)
        return self._commit_command(command_id, change, request, tasks, scope=scope)

    def accept_migration(self, preview, *, tasks=None, cancelled=None):
        """Persist pending edits and every prepared step before exposing any migration event."""
        self._require_open()
        migrations = self.app.migrations
        with migrations._acceptance(preview, cancelled) as (staged, publication):
            if staged is None:
                # Replays and empty plans never flush unrelated pending edits.
                self._require_current()
                revision = preview.result.revision
                if self._stamp[0].get(revision.project_id, -1) < revision.number:
                    raise ProjectConflict("This revision is only in memory. Flush the journal first.")
                with publication():
                    return preview.result
            pending = tuple((key, ("apply", staged.accepted_change(key)), None) for key in preview.command_ids)
            try:
                self._save(False, tasks, pending=pending, migration=publication)
            except JournalCommitUnknown:
                # Reopen and inspect the receipts before deciding whether to replan.
                migrations._retire(preview)
                raise
            return preview.result

    def _plan_transition(self, event, previous, validate, *, change=None):
        """Publish a control event alone or atomically with its matching project receipt."""
        self._require_open()
        from ..workflow.plan_log import encode, prepare, record
        app = self.app
        if app._plans.get(event.key) is not previous:
            raise ProjectConflict("Outdated adaptive workflow.")
        successor = prepare(app, event, change)
        raw = encode(event)

        def check():
            validate(successor)
            app.commands._require_open()
            if app.store.current(event.revision.project_id).revision != event.revision:
                raise ProjectConflict("Project changed during adaptive execution.")

        if change is None:
            with app.commands._write_guard():
                check()
                self._save(False, None, delivery=successor.command, plan=raw, final_check=check)
        else:
            self._apply(event.receipt, change, None, validate=check, plan=raw)
        record(app, event.key, successor, raw)
        self._plan_cursor += 1
        return successor

    def _apply(self, command_id, change, tasks, *, validate=None, plan=None, scope=None, credit=None):
        self._require_open()
        session = self.app.commands
        session._require_open()
        request = ("apply", change)
        previous = session._replay(command_id, request)
        if previous is not None:
            if plan is not None:
                raise ProjectConflict("Adaptive command already used.")
            self.flush(tasks=tasks)
            return previous
        if type(change) is not ProjectChange:
            raise TypeError("Expected a ProjectChange.")
        return self._commit_command(command_id, change, request, tasks, validate=validate, plan=plan, scope=scope,
                                    credit=credit)

    def _commit_command(self, command_id, change, request, tasks, *, validate=None, plan=None, scope=None,
                        credit=None):
        published = None

        def persist():
            nonlocal published
            if validate is not None:
                validate()
            if scope is not None:
                self._require_clean_project(scope)
            # Like flush(), persist the prepared edit beside the action receipt.
            # Replay must never need the original handler.
            action = change if request[0] == "action" else None
            published = self._save(False, tasks, pending=((command_id, request, action),), change=change,
                                   delivery=command_id if validate is not None else None, plan=plan, scope=scope,
                                   final_check=validate)

        with _phase("accept"):
            state = self.app.commands._publish(command_id, change, request, before_publish=persist, credit=credit)
        self._saved(*published)
        return state

    def _require_clean_project(self, scope):
        self._require_open()
        self.app.commands._require_open()
        if scope.closed:
            raise ScopeClosed("Project view is closed.")
        if self._uncertain:
            raise ProjectConflict("Reopen the journal and reconcile the uncertain command.")
        if self._has_pending():
            raise PendingProjectEdits("Resolve pending session edits before using a journal project.")

    def _save(self, full, tasks, pending=(), delivery=None, plan=None, deduplicate=False,
              only_if_smaller=False, migration=None, change=None, scope=None, preview_recovery_directory=None,
              final_check=None):
        from ..resources.storage import _admit
        root = self._root
        with _phase("journal"), self._locked(preview_recovery_directory):
            if self._plan_cursor != len(self.app._plan_events):
                raise ProjectConflict("Adaptive history changed through another journal.")
            if only_if_smaller and (self._cursor != len(self.app.commands._events)
                                    or self._stamp != _stamp(self.app.store)):
                raise ProjectConflict("Flush pending edits before optional compaction.")
            validate = writing.publication_check(self.app)
            if self._head is None:
                if any(p.name != JOURNAL_LOCK for p in root.iterdir()):
                    raise FileExistsError("Journal creation requires an empty directory.")
            else:
                self._checked_head(verify_catalog=full)
                if full:
                    positions = None if preview_recovery_directory is None else set()
                    with _phase("journal_verify"):
                        current = _verify_chain(root, self._head, positions=positions)
                    if positions is not None:
                        from ..sdk.preview_recovery import _upgrade_before_compaction
                        _upgrade_before_compaction(preview_recovery_directory, self, positions)
            history = self._tasks if tasks is None else tasks.history()
            if (not full and not pending and plan is None and self._cursor == len(self.app.commands._events)
                    and self._stamp == _stamp(self.app.store) and self._tasks == history):
                validate()
                return JournalWrite(0, 0, 0)
            budget = writing.budget_for(self.app)
            if self._embedded is not None:
                from .project_file import sync_catalog
                # Migration steps live in a private staged session until HEAD.
                # Include intermediate outputs, even if the last selection omits them.
                additions = () if change is None else change.revisions
                if migration is not None:
                    additions = tuple(row for _, request, _ in pending for row in request[1].revisions)
                sync_catalog(self, additions, budget)
            metrics = _counters()
            with ExitStack() as admission:
                with writing.workspace() as window:
                    with _phase("journal_encode"):
                        if full:
                            # Linked session formats 5–8 already reject the old writer.
                            linked_from = None
                            generation, count, previous = uuid4().hex, 0, None
                            session = writing.Session(self.app, history, window, True, deduplicate)
                            parts = session.parts
                            commands = len(self.app.commands._events)
                            size = session.measure() if budget is not None or only_if_smaller else None
                        else:
                            generation, count, previous, linked_from = _parse_marker(self._head)
                            prefix = None if tasks is None else _task_prefix(self._tasks, history)
                            parts = _delta(self.app, self._stamp, self._cursor, history, prefix, pending, plan, window)
                            if parts is None:
                                return JournalWrite(0, 0, 0)
                            count += 1
                            # During direct publication the command is still private.
                            # flush() and old b7 deltas already have their links in memory.
                            if linked_from is None and (self.app.commands._action_runs or any(
                                    action is not None and action.run is not None for _, _, action in pending)):
                                linked_from = count
                            commands = len(self.app.commands._events) - self._cursor + len(pending)
                            size = sum(map(len, parts())) if budget is not None else None
                    if size is not None:
                        # Both digests in HEAD have fixed widths.
                        total = size + len(_head(generation, count, "0" * 64, linked_from))
                        if only_if_smaller and total >= current.verified_bytes + len(self._head):
                            validate()
                            if metrics is not None:
                                metrics.serialized_bytes += total
                            return JournalWrite(0, total, 0)
                        admission.enter_context(_admit(budget, root, total))
                    segment = _path(root, generation, count)
                    with _phase("journal_segment"):
                        try:
                            written, digest = writing.stage(segment, parts(), window, expected=size,
                                                            sync_directory=True, previous=previous, validate=validate)
                        except BaseException:
                            self._discard_unpublished(segment)
                            raise
                try:
                    head = _head(generation, count, digest, linked_from)
                    total = written + len(head)
                    with _phase("journal_readback"):
                        actual, size = _read_segment(segment, previous)
                        if actual != digest or size != written:
                            raise OSError("Journal segment failed readback.")
                    validate()
                    self._require_open()
                except BaseException:
                    self._discard_unpublished(segment)
                    raise
                if metrics is not None:
                    metrics.serialized_bytes += total
                    metrics.written_bytes += written
                    metrics.verified_bytes += size
                if full:
                    operation = "create" if self._head is None else "compact"
                elif migration is not None:
                    operation = "migration"
                else:
                    operation = pending[0][1][0] if pending else "flush"
                command = delivery or (pending[-1][0] if pending else None)
                written += self._commit_head(segment, head, operation, command, migration, validate, scope,
                                             change, final_check, group=plan is not None)
                if metrics is not None:
                    metrics.written_bytes += len(head)
            if pending and migration is None:
                return head, history
            self._saved(head, history)
            if full:
                self._cleanup_pending = not _cleanup(root, generation, count, self._embedded)
            return JournalWrite(commands, total, written)

    def _commit_head(self, segment, head, operation, command, migration, validate, scope, change, final_check,
                     *, group):
        """Retain project and migration guards through marker replacement and readback."""
        with _phase("journal_publish"), ExitStack() as boundary:
            attempted = False

            def publish(source, target):
                nonlocal attempted
                # The segment and HEAD temp file have both been synced. Recheck
                # live authority here even for plan events with no ProjectChange.
                rechecks = []
                if final_check is not None:
                    rights = self.app.permissions._publication(final_check, group=group)
                    rechecks.append(boundary.enter_context(rights))
                if change is not None:
                    rechecks.append(boundary.enter_context(self.app._permission_guard(change)))
                if migration is not None:
                    boundary.enter_context(migration(self.app.lifecycle._guard))
                if scope is not None:
                    boundary.enter_context(scope._guard())
                    self._require_clean_project(scope)
                validate(cooperative=False)
                boundary.enter_context(self.app.lifecycle._guard())
                self._require_open()
                for recheck in rechecks:
                    recheck()
                attempted = True
                self._publish(source, target)

            try:
                written = _write_atomic(self._root / "HEAD", head, sync_directory=True, verify=True,
                                        publish=publish)
                if _read_head(self._root) != head:
                    raise OSError("Journal HEAD failed readback.")
                return written
            except OSError as error:
                self._recover_candidate(segment)
                # Grant denial and missing external data are also OSError subclasses.
                if not attempted:
                    raise
                self._uncertain = True
                if (metrics := _counters()) is not None:
                    metrics.commit_unknown += 1
                raise JournalCommitUnknown(command, operation=operation,
                                           position=sha256(head).hexdigest(), cause=error) from error
            except BaseException:
                self._recover_candidate(segment)
                if attempted:
                    self._uncertain = True
                raise

    def _recover_candidate(self, segment):
        # Under the writer lock only the unchanged prior position permits removal.
        # For a fresh journal that position is an absent marker. An unreadable
        # marker is ambiguous, so leave the segment for verified recovery.
        try:
            marker = self._root / "HEAD"
            if self._head is None:
                marker.stat()
            elif _read_head(self._root) == self._head:
                self._discard_unpublished(segment)
        except FileNotFoundError:
            if self._head is None:
                self._discard_unpublished(segment)
        except OSError:
            pass

    def _discard_unpublished(self, path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            self._cleanup_pending = True
            if (metrics := _counters()) is not None:
                metrics.cleanup_deferred += 1


def _validate_position(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a saved journal position.")


def _recovery_source(directory, **options):
    platform_storage._validate_timeout(options.get("storage_timeout"))
    from .catalog_io import check_limit
    check_limit(options.get("catalog_limit"))
    limit = options.get("inline_limit")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("Invalid history byte limit.")
    if type(options.get("embedded")) is not bool or options["embedded"] and options.get("resolver") is not None:
        raise ValueError("Select either a resolver or embedded data.")
    try:
        return SessionJournal.open(directory, cleanup=False, **options)
    except ProjectConflict:
        raise
    except (ValueError, KeyError, IndexError, AttributeError) as error:
        raise JournalInvalid("Journal verification failed.") from error


def inspect_journal(directory, *, embedded=False, resolver=None, inline_limit=None, storage_timeout=None,
                    catalog_limit=None):
    """Check history, receipts and external data without reclaiming orphaned files."""
    with _recovery_source(directory, embedded=embedded, resolver=resolver, inline_limit=inline_limit,
                          storage_timeout=storage_timeout, catalog_limit=catalog_limit) as journal:
        return asdict(journal.verify(include_external=True))


def recover_journal(directory, target, *, expected_position, backup=None, embedded=False,
                    resolver=None, inline_limit=None, storage_budget=None, storage_timeout=None,
                    expected_catalog_id=None, catalog_limit=None):
    """Copy one complete, pinned generation to a new directory, including external revisions.

    A missing or unreadable generation may be recovered from a self-contained
    backup at exactly the same position. A different HEAD, failed admission or
    lock contention never authorizes switching to a backup.
    """
    _validate_position(expected_position)
    if expected_catalog_id is not None:
        _validate_position(expected_catalog_id)
    path = _destination(target)
    for source in (directory, backup):
        if source is not None and path.is_relative_to(Path(source).resolve()):
            raise ValueError("Restore outside the original and backup directories.")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    options = dict(inline_limit=inline_limit, storage_timeout=storage_timeout,
                   expected_position=expected_position, expected_catalog_id=expected_catalog_id,
                   catalog_limit=catalog_limit)
    origin = "primary"
    reason = None
    try:
        journal = _recovery_source(directory, embedded=embedded, resolver=resolver, **options)
    except (OSError, JournalInvalid) as error:
        if backup is None:
            raise
        if isinstance(error, JournalInvalid):
            reason = "journal.invalid"
        elif isinstance(error, FileNotFoundError):
            reason = "storage.missing"
        elif error.errno in (errno.EIO, errno.ENODEV, errno.ENXIO):
            reason = "storage.device"
        else:
            raise
        origin = "backup"
    # Leave the exception handler before opening a second project. A damaged
    # source's traceback can otherwise keep the entire first history alive.
    if origin == "backup":
        from .project_file import has_catalog
        contained = (Path(backup) / _EXTERNAL).is_dir() or has_catalog(Path(backup))
        journal = _recovery_source(backup, embedded=contained, **options)
    with journal:
        report = journal.backup(path, include_external=True, storage_budget=storage_budget)
        return dict(asdict(report), source=origin, primary_error=reason, embedded=True)

