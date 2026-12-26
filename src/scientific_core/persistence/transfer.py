"""Atomic scientific-history replication under the store's single-writer contract."""

from dataclasses import replace

from ..transport import DataResolver
from ..identity import NamespaceId, ObjectId, RevisionRef
from ..revisions import ObjectRevision
from .state import capture, restore


class IdentityConflict(ValueError):
    """The same full identity has different immutable records."""


def replicate(source, destination, *, origin=None, resolver: DataResolver | None = None):
    """Merge revisions and runs. An unscoped legacy source requires an explicit origin."""
    namespace = source.namespace or origin
    if type(namespace) is not NamespaceId or (origin is not None and origin != namespace):
        raise ValueError("A consistent source namespace is required.")
    if destination.namespace is None:
        raise ValueError("Replication requires a named destination.")

    def qualify(ref):
        if ref.object_id.namespace is not None:
            return ref
        return RevisionRef(ObjectId(ref.object_id.value, namespace), ref.revision_id)

    existing = capture(destination)
    revisions = {rev.ref: rev for rev in existing.revisions}
    runs = {(run.namespace, run.run_id): run for run in existing.runs}
    added = {}
    new_runs = []
    for rev in source.revisions.entries():
        entry = replace(rev, ref=qualify(rev.ref), parents=tuple(qualify(p) for p in rev.parents))
        if entry.ref in revisions:
            if revisions[entry.ref] != entry:
                raise IdentityConflict(f"Conflicting revision {entry.ref}")
        else:
            revisions[entry.ref] = entry
            added[entry.ref] = entry
    for run in source.provenance.entries():
        def bindings(items):
            return tuple(replace(item, ref=qualify(item.ref)) for item in items)
        entry = replace(run, namespace=run.namespace or namespace, inputs=bindings(run.inputs),
                        outputs=bindings(run.outputs))
        key = (entry.namespace, entry.run_id)
        if key in runs:
            if runs[key] != entry:
                raise IdentityConflict(f"Conflicting run {key}")
        else:
            runs[key] = entry
            new_runs.append(entry)
    candidate = replace(existing, revisions=tuple(revisions.values()), runs=tuple(runs.values()))
    restore(candidate, resolver=resolver)
    destination.revisions._commit(added)
    for entry in new_runs:
        destination.provenance._commit(entry, dict.fromkeys((b.ref for b in entry.outputs),
                                                            (entry.namespace, entry.run_id)))
    return len(added), len(new_runs)


def independent_copy(source, new_ref):
    """Create the first revision of a distinct object, linked to its source."""
    if new_ref.object_id == source.ref.object_id:
        raise ValueError("An independent copy needs a different object identity.")
    return ObjectRevision(new_ref, source.snapshot, (source.ref,))
