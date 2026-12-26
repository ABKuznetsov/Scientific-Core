"""Typed, application-assigned object, revision, schema and project identities."""

from __future__ import annotations

from dataclasses import dataclass
import re
from uuid import uuid4


_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def _check_identifier(value: str, label: str) -> None:
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be an opaque identifier of up to 128 characters.")


@dataclass(frozen=True, slots=True)
class NamespaceId:
    value: str

    def __post_init__(self):
        _check_identifier(self.value, "Namespace ID")

    @classmethod
    def new(cls):
        return cls(uuid4().hex)


@dataclass(frozen=True, slots=True)
class StorageId:
    value: str

    def __post_init__(self):
        _check_identifier(self.value, "Storage ID")

    @classmethod
    def new(cls):
        return cls(uuid4().hex)


@dataclass(frozen=True, slots=True)
class ObjectId:
    """Logical object identity; not derived from content."""

    value: str
    namespace: NamespaceId | None = None

    def __post_init__(self) -> None:
        _check_identifier(self.value, "Object ID")
        if self.namespace is not None and type(self.namespace) is not NamespaceId:
            raise TypeError("Expected a NamespaceId.")


@dataclass(frozen=True, slots=True)
class RevisionId:
    """An opaque revision identifier scoped to an object."""

    value: str

    def __post_init__(self) -> None:
        _check_identifier(self.value, "Revision ID")


@dataclass(frozen=True, slots=True)
class RevisionRef:
    """The pair that identifies a specific revision in a history."""

    object_id: ObjectId
    revision_id: RevisionId

    def __post_init__(self) -> None:
        if type(self.object_id) is not ObjectId or type(self.revision_id) is not RevisionId:
            raise TypeError("A revision reference needs an ObjectId and a RevisionId.")


@dataclass(frozen=True, slots=True)
class SchemaRef:
    """A named and versioned type owned by the application that encodes it."""

    type_id: str
    version: int

    def __post_init__(self) -> None:
        _check_identifier(self.type_id, "Schema type ID")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("A schema version must be a positive integer.")


@dataclass(frozen=True, slots=True)
class ProjectRevision:
    """A project-scoped state stamp, separate from object history."""

    project_id: str
    number: int

    def __post_init__(self) -> None:
        _check_identifier(self.project_id, "Project ID")
        if type(self.number) is not int or self.number < 0:
            raise ValueError("A project revision must be a nonnegative integer.")

    def next(self) -> ProjectRevision:
        """Return the next value without changing the existing stamp."""
        return ProjectRevision(self.project_id, self.number + 1)


@dataclass(frozen=True, slots=True)
class ContractRef:
    """An exact operation contract, independent of method implementation."""

    operation_id: str
    version: int

    def __post_init__(self):
        _check_identifier(self.operation_id, "Operation ID")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Expected a positive contract version.")
