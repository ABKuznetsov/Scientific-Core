"""Standard-library-only foundation for scientific applications."""

from .identity import ContentFingerprint, NamespaceId, StorageId, ObjectId, ProjectRevision, RevisionId, RevisionRef, SchemaRef
from .revisions import ExternalSnapshot, ObjectRevision, RevisionHistory, Snapshot

__all__ = [
    "ContentFingerprint",
    "NamespaceId", "StorageId", "ObjectId",
    "ExternalSnapshot", "ObjectRevision",
    "ProjectRevision",
    "RevisionHistory",
    "RevisionId",
    "RevisionRef",
    "SchemaRef",
    "Snapshot",
]
