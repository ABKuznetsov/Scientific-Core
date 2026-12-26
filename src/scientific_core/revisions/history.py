"""Immutable encoded snapshots and a small in-memory revision history."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256

from ..transport import DataRef
from ..identity import ContentFingerprint, ObjectId, RevisionRef, SchemaRef


@dataclass(frozen=True, slots=True)
class Snapshot:
    """An opaque, application-encoded payload with its scientific type."""

    schema: SchemaRef
    payload: bytes
    fingerprint: ContentFingerprint = field(init=False)

    def __post_init__(self) -> None:
        if type(self.schema) is not SchemaRef or type(self.payload) is not bytes:
            raise TypeError("A snapshot needs a SchemaRef and immutable payload bytes.")
        fingerprint = ContentFingerprint("raw-bytes-v1", sha256(self.payload).hexdigest())
        object.__setattr__(self, "fingerprint", fingerprint)


@dataclass(frozen=True, slots=True)
class ExternalSnapshot:
    """Immutable schema and content address, independent of file location."""
    schema: SchemaRef
    content: DataRef

    def __post_init__(self):
        if type(self.schema) is not SchemaRef or type(self.content) is not DataRef:
            raise TypeError("Expected a schema and content reference.")

    @property
    def fingerprint(self) -> ContentFingerprint:
        return self.content.fingerprint


@dataclass(frozen=True, slots=True)
class ObjectRevision:
    """One saved snapshot and explicit parent links, possibly across objects."""

    ref: RevisionRef
    snapshot: Snapshot | ExternalSnapshot
    parents: tuple[RevisionRef, ...] = ()

    def __post_init__(self) -> None:
        if type(self.ref) is not RevisionRef or type(self.snapshot) not in (Snapshot, ExternalSnapshot):
            raise TypeError("An object revision needs a RevisionRef and a Snapshot.")
        if type(self.parents) is not tuple or any(type(parent) is not RevisionRef for parent in self.parents):
            raise TypeError("Revision parents must be a tuple of revision references.")
        if self.ref in self.parents or len(set(self.parents)) != len(self.parents):
            raise ValueError("Revision parent links must be unique and cannot point to the revision itself.")


@dataclass(frozen=True, slots=True)
class HistoryUsage:
    revisions: int
    inline_bytes: int
    unique_bytes: int
    unique_payloads: int
    limit: int | None


class RevisionHistory:
    """Single-writer, in-memory history; parents must already be present."""

    def __init__(self, *, require_namespace=False) -> None:
        self.require_namespace = require_namespace
        self._by_object: dict[ObjectId, list[ObjectRevision]] = {}
        self._ordinal: dict[RevisionRef, int] = {}
        self._revisions: dict[RevisionRef, ObjectRevision] = {}
        self._inline = {}
        self._parameters = {}
        self._total = self._unique = 0
        self._limit = None
        self._memory = None

    def _parameter(self, snapshot, pending):
        """Share immutable bytes across parameter fields, results and compacted receipts."""
        if snapshot is None:
            return None
        key = snapshot.fingerprint
        revision = self._inline.get(key)
        first = revision.snapshot if revision is not None else self._parameters.get(key)
        if first is None:
            first = pending.setdefault(key, snapshot)
        if first.payload != snapshot.payload:
            raise ValueError("Conflicting bytes for one content fingerprint.")
        if first.payload is snapshot.payload:
            return snapshot
        return first if first.schema == snapshot.schema else Snapshot(snapshot.schema, first.payload)

    def usage(self):
        """Logical and retained inline payload bytes in this history only."""
        return HistoryUsage(len(self._revisions), self._total, self._unique, len(self._inline), self._limit)

    def set_inline_limit(self, limit):
        """Limit distinct inline payloads without evicting any accepted revision."""
        if limit is not None:
            if type(limit) is not int or limit < 0:
                raise ValueError("Invalid history byte limit.")
            if limit < self._unique:
                raise MemoryError("Existing inline history exceeds this limit.")
        self._limit = limit

    def append(self, revision: ObjectRevision) -> None:
        pending = self._prepare((revision,))
        if self._memory is None:
            self._commit(pending)
        else:
            with self._memory.stage(pending.values(), ()):
                self._commit(pending)

    def _prepare(self, revisions: tuple[ObjectRevision, ...]) -> dict[RevisionRef, ObjectRevision]:
        pending = {}
        additions = {}
        size = self._unique
        for revision in revisions:
            if type(revision) is not ObjectRevision:
                raise TypeError("History only accepts object revisions.")
            if self.require_namespace and revision.ref.object_id.namespace is None:
                raise ValueError("Named stores require qualified object IDs.")
            if revision.ref in self._revisions or revision.ref in pending:
                raise ValueError("A revision reference already exists in this history.")
            if any(parent not in self._revisions and parent not in pending for parent in revision.parents):
                raise ValueError("All parents must already exist in this history.")
            snapshot = revision.snapshot
            if type(snapshot) is Snapshot:
                key = snapshot.fingerprint
                original = self._inline.get(key)
                first = original.snapshot if original is not None else additions.get(key)
                if first is None:
                    size += len(snapshot.payload)
                    if self._limit is not None and size > self._limit:
                        raise MemoryError("Inline history byte limit exceeded.")
                    first = self._parameters.get(key, snapshot)
                    additions[key] = first
                if first.payload != snapshot.payload:
                    raise ValueError("Conflicting bytes for one content fingerprint.")
                elif first.payload is not snapshot.payload:
                    shared = first if snapshot.schema == first.schema else Snapshot(snapshot.schema, first.payload)
                    revision = replace(revision, snapshot=shared)
            pending[revision.ref] = revision
        return pending

    def _commit(self, pending: dict[RevisionRef, ObjectRevision]) -> None:
        for ref, revision in pending.items():
            snapshot = revision.snapshot
            if type(snapshot) is Snapshot:
                self._total += len(snapshot.payload)
                if snapshot.fingerprint not in self._inline:
                    # The first revision also supplies the stable ordinal for v7 reuse.
                    self._inline[snapshot.fingerprint] = revision
                    self._unique += len(snapshot.payload)
            self._ordinal[ref] = len(self._ordinal)
            self._by_object.setdefault(ref.object_id, []).append(revision)
        self._revisions.update(pending)

    def get(self, ref: RevisionRef) -> ObjectRevision:
        if type(ref) is not RevisionRef:
            raise TypeError("History lookup needs a RevisionRef.")
        return self._revisions[ref]

    def entries(self) -> tuple[ObjectRevision, ...]:
        return tuple(self._revisions.values())

    def for_object(self, object_id: ObjectId) -> tuple[ObjectRevision, ...]:
        """Return one object's revisions in append order, including branches."""
        if type(object_id) is not ObjectId:
            raise TypeError("Object history lookup needs an ObjectId.")
        return tuple(self._by_object.get(object_id, ()))
