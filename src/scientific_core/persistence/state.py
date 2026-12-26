"""Portable snapshot boundary for adapters. Access to the source is serialized."""

from dataclasses import dataclass

from ..transport import DataResolver
from ..identity import NamespaceId, StorageId
from ..project import ProjectState, ProjectStore
from ..provenance import ProvenanceRecord
from ..revisions import ExternalSnapshot, ObjectRevision


@dataclass(frozen=True, slots=True)
class CoreStateSnapshot:
    revisions: tuple[ObjectRevision, ...]
    runs: tuple[ProvenanceRecord, ...]
    states: tuple[ProjectState, ...]

    namespace: NamespaceId | None = None
    storage_id: StorageId | None = None

    def __post_init__(self):
        if (self.namespace is None) != (self.storage_id is None):
            raise ValueError("Incomplete store identity.")
        for entries, kind in ((self.revisions, ObjectRevision), (self.runs, ProvenanceRecord),
                              (self.states, ProjectState)):
            if type(entries) is not tuple or any(type(entry) is not kind for entry in entries):
                raise TypeError("Invalid snapshot entries.")


def capture(store: ProjectStore) -> CoreStateSnapshot:
    return CoreStateSnapshot(store.revisions.entries(), store.provenance.entries(), store.states(), store.namespace, store.storage_id)


def external_refs(snapshot: CoreStateSnapshot):
    return tuple(_external_refs(snapshot.revisions))


def _external_refs(revisions):
    sizes = {}
    for revision in revisions:
        if isinstance(revision.snapshot, ExternalSnapshot):
            ref = revision.snapshot.content
            if ref.fingerprint in sizes:
                if sizes[ref.fingerprint] != ref.size:
                    raise ValueError("Inconsistent external content sizes.")
            else:
                sizes[ref.fingerprint] = ref.size
                yield ref


def _verify_external(app, index=None):
    from ..transport.disk import _checkpoint
    resolver = app.runtime.resolver
    _verify_layouts(app.store, resolver)
    refs = _external_refs(app.store.revisions._revisions.values())
    if index is not None and index.catalog is resolver:
        from .block_audit import verify_many
        budget = app._history_memory.host.memory if app._history_memory else None
        verify_many(index, refs, budget=budget)
        return
    for ref in refs:
        _checkpoint()
        if resolver is None:
            raise ValueError("Restoring external snapshots requires a resolver.")
        resolver.verify(ref)
    _checkpoint()


def _verify_layouts(store, resolver):
    from ..data import ArrayCatalog
    if isinstance(resolver, ArrayCatalog):
        from ..data.grids import _check_grid_revisions
        _check_grid_revisions(resolver, store.revisions._revisions, {})
        for ref, shape in store.provenance._array_shapes.items():
            try:
                desc = resolver.source(ref).descriptor
            except KeyError:
                raise ValueError("Missing mapped array declaration.") from None
            if desc.shape != shape or desc.content != store.revisions.get(ref).snapshot.content:
                raise ValueError("Stored mapping disagrees with array layout.")


def restore(snapshot: CoreStateSnapshot, *, resolver: DataResolver | None = None) -> ProjectStore:
    for ref in external_refs(snapshot):
        if resolver is None:
            raise ValueError("Restoring external snapshots requires a resolver.")
        resolver.verify(ref)
    store = ProjectStore(namespace=snapshot.namespace, storage_id=snapshot.storage_id)
    for revision in snapshot.revisions:
        store.revisions.append(revision)
    for run in snapshot.runs:
        store.provenance.append(run)
    for state in snapshot.states:
        store._restore_state(state)
    _verify_layouts(store, resolver)
    return store
