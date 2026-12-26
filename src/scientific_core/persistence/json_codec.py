"""Reference JSON encoding, versions 1 through 8. Binary snapshots use strict base64."""

import base64
import json
from hashlib import sha256
from functools import lru_cache

from ..identity import NamespaceId, StorageId, ContractRef, ContentFingerprint, ObjectId, ProjectRevision, RevisionId, RevisionRef, SchemaRef
from ..release import Release
from ..project import ProjectState
from ..provenance import Binding, ExecutionDetails, IndexRegion, MethodIdentity, ProvenanceRecord, ValueMap
from ..transport import DataRef
from ..revisions import ExternalSnapshot, ObjectRevision, Snapshot
from .state import CoreStateSnapshot


def _ref(ref):
    pair = [ref.object_id.value, ref.revision_id.value]
    return [ref.object_id.namespace.value, *pair] if ref.object_id.namespace else pair


def _digest(value):
    return [value.profile, value.sha256]


def _snapshot(value, window=None):
    if isinstance(value, ExternalSnapshot):
        return {"schema": [value.schema.type_id, value.schema.version],
                "size": value.content.size, "fingerprint": _digest(value.fingerprint)}
    payload = value.payload
    if window is None or len(payload) <= window // 2:
        payload = base64.b64encode(payload).decode("ascii")
    return {"schema": [value.schema.type_id, value.schema.version],
            "payload": payload,
            "fingerprint": _digest(value.fingerprint)}


def _run(run, version, window=None):
    def bindings(values):
        pairs = ([b.role, _ref(b.ref)] for b in values)
        return pairs if window is not None and len(values) > 32 else list(pairs)

    method = run.method
    data = {
        **({"release": [run.release.provider_id, run.release.version, _digest(run.release.digest)]
                         if run.release else None} if version >= 3 else {}),
        "id": run.run_id,
        "contract": [run.contract.operation_id, run.contract.version] if run.contract else None,
        "method": [method.method_id, method.implementation_id, method.version,
                   _digest(method.digest) if method.digest else None],
        "inputs": bindings(run.inputs),
        "outputs": bindings(run.outputs),
        "parameters": _snapshot(run.parameters, window),
        "requested": _snapshot(run.requested_parameters, window) if run.requested_parameters else None,
    }
    if version >= 6:
        data["namespace"] = run.namespace.value if run.namespace else None
    if version >= 8:
        data["value_maps"] = [[m.output, m.input, [m.target.shape, m.target.ranges],
                               [m.source.shape, m.source.ranges], m.mode, m.axes, m.reverse]
                              for m in run.value_maps]
    if version >= 4:
        data["prepared"] = _snapshot(run.prepared_parameters, window) if run.prepared_parameters else None
        d = run.details
        data["details"] = None if d is None else {
            "backend": d.backend, "backend_version": d.backend_version,
            "warnings": d.warnings, "reasons": d.reasons,
        }
    return data


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def encode(snapshot: CoreStateSnapshot, *, deduplicate=False) -> bytes:
    return _canonical(_state_document(snapshot, deduplicate=deduplicate))


def _version(revisions, runs, namespace, deduplicate):
    if type(deduplicate) is not bool:
        raise TypeError("Expected a boolean deduplication flag.")
    if any(run.value_maps for run in runs):
        return 8
    if deduplicate:
        return 7
    if namespace or any(r.ref.object_id.namespace for r in revisions) or any(r.namespace for r in runs):
        return 6
    if any(isinstance(r.snapshot, ExternalSnapshot) for r in revisions):
        return 5
    if any(run.prepared_parameters is not None or run.details is not None for run in runs):
        return 4
    return 3 if any(run.release for run in runs) else 2


def _state_document(snapshot, *, deduplicate=False):
    version = _version(snapshot.revisions, snapshot.runs, snapshot.namespace, deduplicate)
    seen = {}

    def pack(index, value):
        if deduplicate and type(value) is Snapshot:
            first = seen.setdefault(value.fingerprint, index)
            if first != index:
                if snapshot.revisions[first].snapshot.payload != value.payload:
                    raise ValueError("Conflicting bytes for one content fingerprint.")
                return {"schema": [value.schema.type_id, value.schema.version],
                        "reuse": first, "fingerprint": _digest(value.fingerprint)}
        return _snapshot(value)

    data = {
        "version": version,
        "revisions": [{"ref": _ref(r.ref), "snapshot": pack(i, r.snapshot),
                       "parents": [_ref(p) for p in r.parents]} for i, r in enumerate(snapshot.revisions)],
        "runs": [_run(r, version) for r in snapshot.runs],
        "states": [{"project": s.revision.project_id, "number": s.revision.number,
                    "refs": [_ref(r) for r in s.refs]} for s in snapshot.states],
    }
    if version >= 6:
        data["store"] = [snapshot.namespace.value, snapshot.storage_id.value] if snapshot.namespace else None
    data["checksum"] = sha256(_canonical(data)).hexdigest()
    return data


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return result


def _array(value, size=None):
    if type(value) is not list or (size is not None and len(value) != size):
        raise ValueError("Invalid state array.")
    return value


def _fields(value, *names):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f"Expected state fields {names}.")
    return value


def _read_ref(value, version):
    if version >= 6 and type(value) is list and len(value) == 3:
        ns, obj, revision = value
        return RevisionRef(ObjectId(obj, NamespaceId(ns)), RevisionId(revision))
    obj, revision = _array(value, 2)
    return RevisionRef(ObjectId(obj), RevisionId(revision))


def _read_snapshot(value, *, external=False, schema=SchemaRef):
    if external and type(value) is dict and "size" in value:
        _fields(value, "schema", "size", "fingerprint")
        return ExternalSnapshot(schema(*_array(value["schema"], 2)),
                                DataRef(ContentFingerprint(*_array(value["fingerprint"], 2)), value["size"]))
    _fields(value, "schema", "payload", "fingerprint")
    payload = value["payload"]
    snapshot = Snapshot(schema(*_array(value["schema"], 2)),
                        payload if type(payload) is bytes else base64.b64decode(payload, validate=True))
    if snapshot.fingerprint != ContentFingerprint(*_array(value["fingerprint"], 2)):
        raise ValueError("Content fingerprint mismatch.")
    return snapshot


def _bindings(values, version):
    result = []
    for value in _array(values):
        role, ref = _array(value, 2)
        result.append(Binding(role, _read_ref(ref, version)))
    return tuple(result)


def _read_map(value):
    def region(spec):
        shape, ranges = _array(spec, 2)
        return IndexRegion(tuple(_array(shape)), tuple(tuple(_array(a, 3)) for a in _array(ranges)))

    output, source, target, origin, mode, axes, reverse = _array(value, 7)
    return ValueMap(output, source, region(target), region(origin), mode=mode,
                    axes=tuple(_array(axes)), reverse=tuple(_array(reverse)))


def _read_run(value, format_version):
    extra = ("contract",) if format_version >= 2 else ()
    namespace = None
    maps = ()
    if format_version >= 8:
        extra += ("value_maps",)
        maps = tuple(_read_map(row) for row in _array(value.get("value_maps")))
    if format_version >= 6:
        extra += ("namespace",)
        if value.get("namespace") is not None:
            namespace = NamespaceId(value["namespace"])
    release = None
    if format_version >= 3:
        extra += ("release",)
        if value.get("release") is not None:
            provider, label, digest = _array(value["release"], 3)
            release = Release(provider, label, ContentFingerprint(*_array(digest, 2)))
    prepared = details = None
    if format_version >= 4:
        extra += ("prepared", "details")
        if value.get("prepared") is not None:
            prepared = _read_snapshot(value["prepared"])
        if value.get("details") is not None:
            d = _fields(value["details"], "backend", "backend_version", "warnings", "reasons")
            details = ExecutionDetails(d["backend"], d["backend_version"],
                                       tuple(_array(d["warnings"])), tuple(_array(d["reasons"])))
    _fields(value, "id", "method", "inputs", "outputs", "parameters", "requested", *extra)
    method, implementation, version, digest = _array(value["method"], 4)
    identity = MethodIdentity(method, implementation, version,
                              None if digest is None else ContentFingerprint(*_array(digest, 2)))
    contract = value.get("contract")
    requested = value["requested"]
    return ProvenanceRecord(value["id"], identity, _bindings(value["inputs"], format_version),
                            _bindings(value["outputs"], format_version), _read_snapshot(value["parameters"]),
                            None if requested is None else _read_snapshot(requested),
                            None if contract is None else ContractRef(*_array(contract, 2)), release,
                            prepared_parameters=prepared, details=details, namespace=namespace, value_maps=maps)


def decode(data: bytes) -> CoreStateSnapshot:
    """Decode values and verify payloads. restore() validates cross-record links."""
    return _decode_document(json.loads(data, object_pairs_hook=_unique_fields))


def _ref_reader(version):
    # Bounded and private to one load. Never intern user identifiers process-wide.
    @lru_cache(maxsize=256, typed=True)
    def object_id(obj, namespace):
        return ObjectId(obj, NamespaceId(namespace) if namespace is not None else None)

    def read(row):
        if version >= 6 and type(row) is list and len(row) == 3:
            ns, obj, number = row
            if ns is None:
                raise ValueError("Missing namespace.")
        else:
            obj, number = _array(row, 2)
            ns = None
        return RevisionRef(object_id(obj, ns), RevisionId(number))
    return read


def _read_revisions(records, version):
    originals = []
    schema = lru_cache(maxsize=128, typed=True)(SchemaRef)
    read = _ref_reader(version)

    def unpack(index, value):
        if version >= 7 and type(value) is dict and "reuse" in value:
            _fields(value, "schema", "reuse", "fingerprint")
            source = value["reuse"]
            if type(source) is not int or not 0 <= source < index or originals[source] is None:
                raise ValueError("Expected an earlier direct inline snapshot.")
            first = originals[source]
            if first.fingerprint != ContentFingerprint(*_array(value["fingerprint"], 2)):
                raise ValueError("Shared snapshot fingerprint mismatch.")
            layout = schema(*_array(value["schema"], 2))
            originals.append(None)
            return first if first.schema == layout else Snapshot(layout, first.payload)
        item = _read_snapshot(value, external=version >= 5, schema=schema)
        if version >= 7:
            originals.append(item if type(item) is Snapshot else None)
        return item

    for i, r in enumerate(records):
        _fields(r, "ref", "snapshot", "parents")
        yield ObjectRevision(read(r["ref"]), unpack(i, r["snapshot"]),
                             tuple(read(p) for p in _array(r["parents"])))


def _read_states(records, version, history=None):
    read = _ref_reader(version)
    def reference(row):
        ref = read(row)
        return ref if history is None else history.get(ref).ref

    for s in records:
        _fields(s, "project", "number", "refs")
        yield ProjectState(ProjectRevision(s["project"], s["number"]),
                           tuple(reference(r) for r in _array(s["refs"])))


def _store_ids(value):
    if value is None:
        return None, None
    ns, storage = _array(value, 2)
    return NamespaceId(ns), StorageId(storage)


def _decode_document(doc):
    if type(doc) is not dict or type(doc.get("version")) is not int or doc["version"] not in (1, 2, 3, 4, 5, 6, 7, 8):
        raise ValueError("Unsupported or missing state format version.")
    checksum = doc.pop("checksum", None)
    if checksum != sha256(_canonical(doc)).hexdigest():
        raise ValueError("State checksum mismatch.")
    version = doc["version"]
    _fields(doc, "version", "runs", "revisions", "states", *(("store",) if version >= 6 else ()))
    try:
        revisions = tuple(_read_revisions(_array(doc["revisions"]), version))
        runs = tuple(_read_run(r, doc["version"]) for r in _array(doc["runs"]))
        states = tuple(_read_states(_array(doc["states"]), version))
        namespace, storage_id = _store_ids(doc.get("store"))
        return CoreStateSnapshot(revisions, runs, states, namespace, storage_id)
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed state record.") from error
