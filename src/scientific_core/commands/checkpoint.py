"""Portable command receipts anchored to the same checkpoint as project data."""

import base64
from dataclasses import fields
from hashlib import sha256
import json

from ..identity import NamespaceId, ContentFingerprint, ContractRef, ObjectId, ProjectRevision, RevisionId, RevisionRef, SchemaRef
from ..persistence import restore
from ..persistence.json_codec import _decode_document, _unique_fields
from ..project import ProjectChange
from ..provenance import Binding, ExecutionDetails, IndexRegion, MethodIdentity, ProvenanceRecord, ValueMap
from ..release import Release
from ..revisions import ExternalSnapshot, ObjectRevision, Snapshot
from ..transport import DataRef
from ..tasks import Status, Task, _check_task

_TYPES = {cls.__name__: cls for cls in (
    NamespaceId, ContentFingerprint, ContractRef, ObjectId, ProjectRevision, RevisionId, RevisionRef, SchemaRef,
    ProjectChange, Binding, ExecutionDetails, IndexRegion, MethodIdentity, ProvenanceRecord, ValueMap, Release, ExternalSnapshot,
    ObjectRevision, Snapshot, DataRef)}


def _pack(value, window=None, *, binary=False):
    if type(value) is bytes:
        if binary or window is not None and len(value) > window // 2:
            return {"bytes": value}
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if type(value) is tuple:
        if window is not None and len(value) > 32:
            return (_pack(item, window, binary=binary) for item in value)
        return [_pack(item, window, binary=binary) for item in value]
    if type(value) in _TYPES.values():
        return {type(value).__name__: {f.name: _pack(getattr(value, f.name), window, binary=binary)
                                       for f in fields(value) if f.init and
                                       (f.name != "value_maps" or value.value_maps)}}
    if value is None or type(value) in (str, int):
        return value
    raise TypeError("Unsupported command field.")


def _unpack(value):
    if type(value) is list:
        return tuple(_unpack(item) for item in value)
    if type(value) is dict:
        if len(value) != 1:
            raise ValueError("Invalid command field.")
        key, contents = next(iter(value.items()))
        if key == "bytes":
            return contents if type(contents) is bytes else base64.b64decode(contents, validate=True)
        return _TYPES[key](**{k: _unpack(v) for k, v in contents.items()})
    return value


def _canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _pack_receipt(request, compact, window):
    if not compact or request[0] != "apply":
        return _pack(request, window)
    change = request[1]
    run = change.run
    refs = (_pack(item.ref, window) for item in change.revisions)
    return ["apply", {"expected": _pack(change.expected), "select": _pack(change.select, window),
                      "remove": _pack(change.remove, window), "restore_from": _pack(change.restore_from),
                      "revisions": list(refs) if len(change.revisions) <= 32 else refs,
                      "run": None if run is None else _pack((run.namespace, run.run_id))}]


def _single_wire(before, ref):
    """Same document as _pack_receipt for a single selected revision."""
    obj = ref.object_id
    ns = None if obj.namespace is None else {"NamespaceId": {"value": obj.namespace.value}}
    key = {"RevisionRef": {"object_id": {"ObjectId": {"value": obj.value, "namespace": ns}},
                           "revision_id": {"RevisionId": {"value": ref.revision_id.value}}}}
    expected = {"ProjectRevision": {"project_id": before.project_id, "number": before.number}}
    return ["apply", {"expected": expected, "select": [key], "remove": [],
                      "restore_from": None, "revisions": [key], "run": None}]


def _unpack_receipt(raw, version, store):
    if version == 1 or raw[0] != "apply":
        return _unpack(raw)
    if len(raw) != 2 or type(raw[1]) is not dict or set(raw[1]) != {
            "expected", "select", "remove", "restore_from", "revisions", "run"}:
        raise ValueError("Invalid compact apply receipt.")
    values = {key: _unpack(value) for key, value in raw[1].items()}
    try:
        values["revisions"] = tuple(store.revisions.get(ref) for ref in values["revisions"])
        if values["run"] is not None:
            namespace, run_id = values["run"]
            values["run"] = store.provenance.get(run_id, namespace=namespace)
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid scientific history reference in receipt.") from error
    return ("apply", ProjectChange(**values))


def _pack_task(t):
    return [t.task_id, list(t.dependencies), t.status.value, t.progress, t.error]


def _pack_tasks(tasks):
    return list(map(_pack_task, tasks))


def _read_task(row):
    task_id, deps, status, progress, error = row
    if type(deps) is not list or type(progress) not in (int, float) or not 0 <= progress <= 1 or type(error) is not str:
        raise ValueError("Malformed task record.")
    return Task(task_id, tuple(deps), Status(status), progress, error)


def _task_history(tasks):
    history = tuple(tasks)
    seen = set()
    for task in history:
        _check_task(task.task_id, task.dependencies, seen)
        seen.add(task.task_id)
    return history


def _unpack_tasks(records):
    return _task_history(map(_read_task, records))


def save_session(app, tasks, *, compact=False, deduplicate=False):
    from ..persistence.writing import session_bytes
    return session_bytes(app, tasks, compact, deduplicate)


def _session_layout(version):
    """Flags for compact apply receipts, adaptive plans and linked action runs."""
    if type(version) is not int or not 1 <= version <= 8:
        raise ValueError("Invalid session version.")
    flags = version - 1
    return bool(flags & 1), bool(flags & 2), bool(flags & 4)


def _action_run(raw, store):
    if raw is None:
        return None
    if type(raw) is not list or len(raw) != 2 or type(raw[1]) is not str:
        raise ValueError("Invalid action run reference.")
    namespace, run_id = raw
    if namespace is not None:
        if (type(namespace) is not dict or set(namespace) != {"NamespaceId"}
                or type(namespace["NamespaceId"]) is not dict or set(namespace["NamespaceId"]) != {"value"}):
            raise ValueError("Invalid action run namespace.")
        namespace = NamespaceId(namespace["NamespaceId"]["value"])
    try:
        return store.provenance.get(run_id, namespace=namespace)
    except KeyError:
        raise ValueError("Unknown action run.") from None


def _restore_receipts(app, records, version):
    from ..identity.keys import _check_identifier

    store = app.store
    session = app.commands
    compact, _, linked = _session_layout(version)
    # Both streams are append-only. Some runs have no command receipt
    # (imports, legacy actions). Linked runs must be an ordered subsequence.
    remaining = iter(store.provenance._runs.values()) if linked else None
    for row in records:
        if type(row) is not list or len(row) not in (3, 4):
            raise ValueError("Invalid command receipt.")
        command_id, raw, target = row[:3]
        if (type(raw) is not list or not raw or
                len(row) != (4 if linked and raw[0] == "action" else 3)):
            raise ValueError("Unexpected action run field.")
        _check_identifier(command_id, "Command ID")
        after = _unpack(target)
        if command_id in session._accepted or type(after) is not ProjectRevision or after.number < 1:
            raise ValueError("Invalid command receipt.")
        state = store.get(after)
        previous = store._states[after.project_id][after.number - 1]
        before = previous.revision
        history = session._histories.get(after.project_id)
        if history and history.head.number >= after.number:
            raise ValueError("Unordered command receipts.")
        if compact and state._pages and raw[0] == "apply":
            # Only accept an exact wire match to an already validated state.
            # An integer in a JSON document must never match a float or bool.
            ref = state._pages[-1][-1]
            if (raw == _single_wire(before, ref)
                    and type(raw[1]["expected"]["ProjectRevision"]["number"]) is int):
                session._record_single(command_id, previous, state, store.revisions.get(ref))
                continue
        request = _unpack_receipt(raw, 2 if compact else 1, store)
        kind = request[0]
        restored = None
        action_run = None
        if kind == "apply":
            if len(request) != 2 or type(request[1]) is not ProjectChange:
                raise ValueError("Invalid change receipt.")
            change = request[1]
            expected = change.expected
            restored = change.restore_from
            if (change.run is not None and store.provenance.get(change.run.run_id, namespace=change.run.namespace) != change.run
                    or any(store.revisions.get(item.ref) != item for item in change.revisions)):
                raise ValueError("Receipt disagrees with scientific history.")
        elif kind == "action":
            if len(request) != 4 or (request[3] is not None and type(request[3]) is not Snapshot):
                raise ValueError("Invalid action receipt.")
            _check_identifier(request[1], "Action ID")
            expected = request[2]
            if linked:
                action_run = _action_run(row[3], store)
        elif kind in ("undo", "redo"):
            if len(request) != 2:
                raise ValueError("Invalid navigation receipt.")
            expected = request[1]
            restored = session._navigation_target(kind, before)
        else:
            raise ValueError("Unknown command kind.")
        if expected != before:
            raise ValueError("Command receipt targets another revision.")
        if restored is not None and store.get(restored)._pages != state._pages:
            raise ValueError("Receipt disagrees with the historical selection.")
        if remaining is not None:
            run = request[1].run if kind == "apply" else action_run
            if run is not None:
                for candidate in remaining:
                    if (candidate.namespace, candidate.run_id) == (run.namespace, run.run_id):
                        break
                else:
                    raise ValueError("Duplicate or unordered command run.")
        session._record(command_id, request, previous, state, action_run=action_run)
    if linked and not session._action_runs:
        raise ValueError("Missing linked action history.")


def _restore_plans(app, plans):
    from ..workflow.plan_log import restore_event, verify_receipts
    if type(plans) is not list or not plans:
        raise ValueError("Missing adaptive history.")
    for event in plans:
        restore_event(app, event)
    verify_receipts(app)


def open_session(application, payload, **options):
    document = json.loads(payload, object_pairs_hook=_unique_fields)
    body = document["body"]
    if (sha256(_canonical(body)).hexdigest() != document["sha256"]
            or ("plans" in body) != _session_layout(body["format"])[1]):
        raise ValueError("Invalid application checkpoint.")
    store = restore(_decode_document(body["project"]), resolver=options.get("resolver"))
    app = application(store, **options)
    try:
        app.task_history = _unpack_tasks(body["tasks"])
        _restore_receipts(app, body["receipts"], body["format"])
        if "plans" in body:
            _restore_plans(app, body["plans"])
        return app
    except BaseException:
        app.close()
        raise
