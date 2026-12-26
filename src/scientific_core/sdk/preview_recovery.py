"""Persist one confirmed project edit independently of the project journal."""
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
import stat

from .. import platform_storage
from ..commands import _feed
from ..commands.checkpoint import _pack, _unpack
from ..data import ArrayCatalog
from ..data.virtual import _array_layout
from ..events import CursorConflict, EventCursor
from ..identity import ObjectId, ProjectRevision, RevisionRef
from ..identity.keys import _check_identifier
from ..persistence import writing
from ..persistence.journal import JournalPositionConflict
from ..persistence.storage import _destination
from ..persistence.streaming import _reader
from ..project import ProjectChange, ProjectConflict, _content_key
from ..resources.storage import _admit
from .compatibility import sdk_diagnostic


@dataclass(frozen=True, slots=True, repr=False)
class _PreviewRetry:
    directory: Path
    base_position: str
    command_id: str
    change: ProjectChange
    review_basis: tuple[EventCursor, str] | None = None
    array_basis: str | None = None


@dataclass(frozen=True, slots=True)
class PreviewReviewDifference:
    """An input or target whose selected revision has changed."""

    role: str
    object_id: ObjectId
    before: RevisionRef | None
    after: RevisionRef | None


@dataclass(frozen=True, slots=True)
class PreviewRecoveryEntry:
    """Status of one recovery file relative to the open project's journal."""

    path: Path
    status: str
    command_id: str | None = None
    revision: ProjectRevision | None = None
    removed: bool = False
    diagnostic_code: str | None = None
    diagnostic_action: str | None = None
    review_status: str | None = None
    review_differences: tuple[PreviewReviewDifference, ...] = ()


class _PreviewReviewConflict(ProjectConflict):
    def __init__(self, review_status, message, differences):
        self.review_status = review_status
        self.differences = differences
        super().__init__(message)


def _with_diagnostic(entry, error):
    diagnostic = sdk_diagnostic(error)
    return replace(entry, diagnostic_code=diagnostic["code"], diagnostic_action=diagnostic["action"])


def _parts(retry, window):
    yield b'{"body":'
    digest = sha256()
    body = {"format": 1, "directory": str(retry.directory), "base_position": retry.base_position,
            "command_id": retry.command_id, "change": _pack(retry.change, window)}
    if retry.review_basis is not None:
        cursor, fingerprint = retry.review_basis
        body.update(format=2, review_basis=[cursor.offset, cursor.digest, fingerprint])
    if retry.array_basis is not None:
        body.update(format=3, array_basis=retry.array_basis)
    for part in writing._cooperative(writing._json(body, window), window):
        digest.update(part)
        yield part
    yield b',"sha256":"' + digest.hexdigest().encode("ascii") + b'"}'


def _save_retry(path, retry, journal, scope, *, previous_digest=None, directory_locked=False, confirm=False):
    target = _destination(path)
    if (target.parent == journal._root or target.name.casefold() == platform_storage.JOURNAL_LOCK
            or target.name.casefold().startswith(".sc-tmp-")):
        raise ValueError("Choose a recovery file outside the journal's storage files.")

    change = retry.change
    if change.run is not None and change.run.inputs:
        store = journal.app.store
        before = store.get(change.expected)
        sources, touched = _review_keys(change)
        keys = touched | {ref.object_id for ref in sources}
        basis = (journal.app.commands.event_cursor(), _basis_fingerprint(store, before, keys))
        retry = replace(retry, review_basis=basis)

    def validate():
        journal._require_clean_project(scope)
        _check_array_basis(journal.app, change, retry.array_basis)

    def publish(source, destination, _):
        lock = nullcontext() if directory_locked else platform_storage.journal_lock(
            destination.parent, timeout=journal.app.storage_timeout)
        with lock:
            if previous_digest is None:
                writing._check_destination(destination, None, False, window)
            else:
                _, digest = _read_retry(destination)
                if digest != previous_digest:
                    raise ProjectConflict("The previous confirmation changed during review.")
            # A format-only upgrade preserves an earlier confirmation. Only
            # a new user decision needs live execution grants at this boundary.
            guard = journal.app._permission_guard(change) if confirm else nullcontext()
            with guard, scope._guard():
                validate()
                platform_storage.replace(source, destination)

    budget = writing.budget_for(journal.app)
    with writing.workspace() as window:
        size = None if budget is None else sum(map(len, _parts(retry, window)))
        with _admit(budget, target.parent, size):
            writing.stage(target, _parts(retry, window), window, expected=size, sync_directory=True,
                          validate=validate, verify=True, publish=publish)


def _load_retry(path):
    return _read_retry(path)[0]


def _read_retry(path):
    path = _destination(path)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected a regular preview recovery file.")
    with path.open("rb", buffering=0) as source, _reader(source) as reader:
        reader.expect('{"body":')
        reader.begin()
        body = reader.value()
        digest = reader.checksum()
        reader.expect(',"sha256":')
        if reader.value() != digest:
            raise ValueError("Preview recovery checksum mismatch.")
        reader.expect("}")
        reader.finish()

    fields = {"format", "directory", "base_position", "command_id", "change"}
    if type(body) is not dict or type(body.get("format")) is not int or body["format"] not in (1, 2, 3):
        raise ValueError("Invalid preview recovery format.")
    if body["format"] == 2 or (body["format"] == 3 and "review_basis" in body):
        fields.add("review_basis")
    if body["format"] == 3:
        fields.add("array_basis")
        if type(body.get("array_basis")) is not str or not re.fullmatch(r"[0-9a-f]{64}", body["array_basis"]):
            raise ValueError("Invalid array review basis.")
    if (set(body) != fields
            or type(body["directory"]) is not str or type(body["base_position"]) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", body["base_position"])):
        raise ValueError("Invalid preview recovery record.")
    directory = Path(body["directory"])
    _check_identifier(body["command_id"], "Command ID")
    try:
        change = _unpack(body["change"])
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Invalid edit in preview recovery record.") from error
    if not directory.is_absolute() or type(change) is not ProjectChange:
        raise ValueError("Invalid preview recovery location or edit.")
    basis = None
    if "review_basis" in fields:
        raw = body["review_basis"]
        if (type(raw) is not list or len(raw) != 3 or type(raw[2]) is not str
                or not re.fullmatch(r"[0-9a-f]{64}", raw[2])):
            raise ValueError("Invalid preview review basis.")
        basis = EventCursor(raw[0], raw[1]), raw[2]
    return _PreviewRetry(directory, body["base_position"], body["command_id"], change,
                         basis, body.get("array_basis")), digest


def _review_keys(change):
    prepared = {revision.ref for revision in change.revisions}
    sources = {binding.ref for binding in change.run.inputs} if change.run else set()
    sources.update(parent for revision in change.revisions for parent in revision.parents if parent not in prepared)
    touched = set(change.remove)
    touched.update(ref.object_id for ref in change.select)
    touched.update(ref.object_id for ref in prepared)
    return sources, touched


def _object_key(item):
    return item.namespace.value if item.namespace else "", item.value


def _basis_fingerprint(store, state, keys):
    selected = {ref.object_id: ref for page in state._pages for ref in page if ref.object_id in keys}
    digest = sha256(b"scientific-core/preview-review/1")
    for key in sorted(keys, key=_object_key):
        _feed(digest, key)
        ref = selected.get(key)
        _feed(digest, None if ref is None else store.revisions.get(ref))
    return digest.hexdigest()


def _array_basis(app, change):
    """Bind exact inputs and the interpretation of every linked grid component."""
    catalog = app.runtime.resolver
    if not isinstance(catalog, ArrayCatalog):
        return None
    sources, touched = _review_keys(change)
    keys = touched | {ref.object_id for ref in sources}
    before = app.store.get(change.expected)
    # Keep the selection paged even when a small edit addresses a large project.
    sources.update(ref for page in before._pages for ref in page if ref.object_id in keys)
    return catalog._basis(sources, app.store.revisions)


def _check_array_basis(app, change, expected):
    if _array_basis(app, change) != expected:
        raise ProjectConflict("The array declarations used by this preview cannot be confirmed.")


def _same_input(app, source, selected):
    if source == selected:
        return True
    if selected is None:
        return False
    original = app.store.revisions.get(source).snapshot
    current = app.store.revisions.get(selected).snapshot
    catalog = app.runtime.resolver
    return (original.schema == current.schema and _content_key(original) == _content_key(current)
            and _array_layout(catalog, source) == _array_layout(catalog, selected))


def _rebase_retry(retry, journal, current, *, position_checked=False):
    change = retry.change
    store = journal.app.store
    if retry.directory != journal._root or change.expected.project_id != current.revision.project_id:
        raise ProjectConflict("The confirmation belongs to another journal or project.")
    if retry.command_id in journal.app.commands._accepted:
        raise ProjectConflict("The confirmation's command ID already has a receipt.")
    if change.run is None or not change.run.inputs:
        raise ProjectConflict("Review requires recorded input revisions.")
    if retry.review_basis is None:
        journal._require_prefix(retry.base_position)
    else:
        cursor, expected = retry.review_basis
        if not position_checked:
            journal._require_current()
        try:
            journal.app.commands._offset(cursor)
        except CursorConflict as error:
            raise JournalPositionConflict("The preview's original command history is unavailable.") from error
    try:
        original = store.get(change.expected)
    except KeyError as error:
        raise ProjectConflict("The preview's original revision is unavailable.") from error

    sources, touched = _review_keys(change)
    keys = touched | {ref.object_id for ref in sources}
    before = {ref.object_id: ref for page in original._pages for ref in page if ref.object_id in keys}
    now = {ref.object_id: ref for page in current._pages for ref in page if ref.object_id in keys}
    if retry.review_basis is not None:
        if _basis_fingerprint(store, original, keys) != expected:
            raise ProjectConflict("The preview's original input or target data no longer match.")
    _check_array_basis(journal.app, change, retry.array_basis)
    if any(not _same_input(journal.app, ref, before.get(ref.object_id)) for ref in sources):
        raise ProjectConflict("An input did not match the original selection.")
    changed_inputs = sorted({ref.object_id for ref in sources if not _same_input(journal.app, ref, now.get(ref.object_id))},
                            key=_object_key)
    changed_targets = sorted((key for key in touched if before.get(key) != now.get(key)), key=_object_key)
    if changed_inputs or changed_targets:
        differences = tuple(
            PreviewReviewDifference(role, key, before.get(key), now.get(key))
            for role, objects in (("input", changed_inputs), ("target", changed_targets))
            for key in objects
        )
        if changed_inputs:
            raise _PreviewReviewConflict("inputs_changed", "An input revision has changed.", differences)
        raise _PreviewReviewConflict("targets_changed", "An object targeted by the preview has changed.", differences)
    selected_inputs = {now[ref.object_id] for ref in sources}
    return replace(change, expected=current.revision), sources | selected_inputs


def _inspect_stale_retry(path, retry, journal, base):
    entry = PreviewRecoveryEntry(path, "stale", retry.command_id)
    change = retry.change
    if change.run is None or not change.run.inputs:
        return _with_diagnostic(replace(entry, review_status="unavailable"), ProjectConflict())
    if retry.review_basis is None:
        # A legacy confirmation needs an explicit verification of the old chain.
        return _with_diagnostic(replace(entry, review_status="legacy"), ProjectConflict())
    try:
        candidate, _ = _rebase_retry(retry, journal, base, position_checked=True)
        journal.app.store._prepare_change(candidate)
    except _PreviewReviewConflict as error:
        return _with_diagnostic(replace(entry, review_status=error.review_status,
                                       review_differences=error.differences), error)
    except (KeyError, ValueError) as error:
        return _with_diagnostic(replace(entry, review_status="unavailable"), error)
    return replace(entry, review_status="ready")


def _inspect_retry(path, journal, base):
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return None, None
        retry, digest = _read_retry(path)
    except OSError as error:
        return _with_diagnostic(PreviewRecoveryEntry(path, "unreadable"), error), None
    except (ValueError, RecursionError):
        return _with_diagnostic(PreviewRecoveryEntry(path, "invalid"), ValueError()), None
    if retry.directory != journal._root or retry.change.expected.project_id != base.revision.project_id:
        return None, None

    try:
        accepted = journal.app.commands._replay(retry.command_id, ("apply", retry.change))
    except ValueError:
        return _with_diagnostic(PreviewRecoveryEntry(path, "conflict", retry.command_id), ProjectConflict()), None
    if accepted is not None:
        return PreviewRecoveryEntry(path, "committed", retry.command_id, accepted.revision), digest
    if retry.base_position != journal.position or retry.change.expected != base.revision:
        return _inspect_stale_retry(path, retry, journal, base), None
    try:
        _check_array_basis(journal.app, retry.change, retry.array_basis)
    except (KeyError, ValueError):
        return _with_diagnostic(PreviewRecoveryEntry(path, "conflict", retry.command_id,
                                                     review_status="unavailable"), ProjectConflict()), None
    return PreviewRecoveryEntry(path, "pending", retry.command_id), digest


def _recovery_paths(directory):
    for path in sorted(directory.iterdir()):
        name = path.name.casefold()
        if name != platform_storage.JOURNAL_LOCK and not name.startswith(".sc-tmp-"):
            yield path


def _upgrade_before_compaction(directory, journal, positions):
    """Preserve available review evidence while both directories are locked."""
    scope = journal.app.lifecycle
    journal._require_clean_project(scope)
    for path in _recovery_paths(directory):
        if not stat.S_ISREG(path.lstat().st_mode):
            continue
        try:
            retry, digest = _read_retry(path)
        except (ValueError, RecursionError):
            # The discovery report continues to expose malformed files.
            continue
        if (retry.directory != journal._root or retry.review_basis is not None
                or retry.command_id in journal.app.commands._accepted
                or retry.base_position not in positions):
            continue
        if retry.change.run is None or not retry.change.run.inputs:
            if retry.base_position == journal.position:
                raise ProjectConflict("Recover the pending confirmation without recorded inputs before compaction.")
            continue
        _check_array_basis(journal.app, retry.change, retry.array_basis)
        _save_retry(path, retry, journal, scope, previous_digest=digest, directory_locked=True)


def _scan_retries(directory, journal, project_id):
    base = journal.app.store.current(project_id)
    entries, pending, committed = [], {}, {}
    for path in _recovery_paths(Path(directory).resolve(strict=True)):
        entry, digest = _inspect_retry(path, journal, base)
        if entry is None:
            continue
        if entry.status == "pending":
            pending.setdefault(entry.command_id, []).append((len(entries), digest))
        elif entry.status == "committed":
            committed[path] = digest
        entries.append(entry)

    for files in pending.values():
        if len({digest for _, digest in files}) > 1:
            for index, _ in files:
                entries[index] = _with_diagnostic(replace(entries[index], status="conflict"), ProjectConflict())
        else:
            for index, _ in files[1:]:
                entries[index] = replace(entries[index], status="duplicate")
    first = next((entry for entry in entries if entry.status == "pending"), None)
    candidate = None if first is None else (first.path, pending[first.command_id][0][1])
    return tuple(entries), candidate, committed


def _remove_committed_retries(entries, committed, journal, project_id, scope):
    if not committed:
        return entries
    directory = next(iter(committed)).parent
    timeout = journal.app.storage_timeout
    result = []
    with journal.app.commands._write_guard(), ExitStack() as locks:
        # A stable lock order also covers two journals sharing a recovery directory.
        for root in sorted({directory, journal._root}):
            locks.enter_context(platform_storage.journal_lock(root, timeout=timeout))
        journal._require_clean_project(scope)
        journal._checked_head()
        base = journal.app.store.current(project_id)
        for entry in entries:
            if entry.path in committed:
                # Check both the file and its exact, durable receipt while the
                # journal and recovery directory are locked.
                current, digest = _inspect_retry(entry.path, journal, base)
                if current != entry or digest != committed[entry.path]:
                    result.append(_with_diagnostic(replace(entry, status="conflict", revision=None),
                                                   ProjectConflict()))
                    continue
                with scope._guard():
                    journal._require_clean_project(scope)
                    try:
                        entry.path.unlink()
                    except OSError as error:
                        entry = _with_diagnostic(entry, error)
                    else:
                        entry = replace(entry, removed=True)
            result.append(entry)
    return tuple(result)
