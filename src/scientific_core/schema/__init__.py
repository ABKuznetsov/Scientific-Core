"""Exact-version discovery and explicit structural validation."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import json

from ..identity import SchemaRef
from ..revisions import ExternalSnapshot, Snapshot


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate structure field.")
    return result


@dataclass(frozen=True, slots=True)
class SchemaStructure:
    """Immutable JSON document with a client-recognizable format identifier."""
    format: str
    document_json: str

    def __post_init__(self):
        if type(self.format) is not str or not self.format.strip():
            raise ValueError("Expected a nonempty structure format.")
        if type(self.document_json) is not str:
            raise TypeError("Expected JSON text.")
        document = json.loads(self.document_json, object_pairs_hook=_unique_fields)
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "document_json", canonical)

    def catalog_entry(self):
        return {"format": self.format, "document": json.loads(self.document_json)}


@dataclass(frozen=True, slots=True)
class SchemaDescriptor:
    ref: SchemaRef
    description: str
    encoding: str
    structure: SchemaStructure | None = None

    def __post_init__(self):
        if type(self.ref) is not SchemaRef:
            raise TypeError("Expected a SchemaRef.")
        if self.structure is not None and type(self.structure) is not SchemaStructure:
            raise TypeError("Expected a SchemaStructure.")
        for value in (self.description, self.encoding):
            if type(value) is not str or not value.strip():
                raise ValueError("Description and encoding must be nonempty text.")


class ValidationStatus(Enum):
    VALID = "valid"
    INVALID = "invalid"
    UNKNOWN_SCHEMA = "unknown_schema"
    VALIDATOR_UNAVAILABLE = "validator_unavailable"
    VALIDATOR_ERROR = "validator_error"


class SchemaRegistry:
    def __init__(self):
        self._schemas: dict[SchemaRef, SchemaDescriptor] = {}
        self._validators: dict[SchemaRef, Callable[[Snapshot | ExternalSnapshot], bool]] = {}

    def register(self, descriptor: SchemaDescriptor) -> None:
        if type(descriptor) is not SchemaDescriptor:
            raise TypeError("Expected a SchemaDescriptor.")
        existing = self._schemas.setdefault(descriptor.ref, descriptor)
        if existing != descriptor:
            raise ValueError(f"Conflicting descriptor for {descriptor.ref}.")

    def get(self, ref: SchemaRef) -> SchemaDescriptor:
        return self._schemas[ref]

    def versions(self, type_id: str) -> tuple[SchemaRef, ...]:
        """Registered exact versions, without choosing a preferred reader."""
        from ..identity.keys import _check_identifier
        _check_identifier(type_id, "Schema type ID")
        return tuple(sorted((ref for ref in self._schemas if ref.type_id == type_id),
                            key=lambda ref: ref.version))

    def availability(self, ref: SchemaRef) -> str:
        """Describe registration only. No payload or validator is accessed."""
        if type(ref) is not SchemaRef:
            raise TypeError("Expected a SchemaRef.")
        if ref not in self._schemas:
            return "unknown_schema"
        return "available" if ref in self._validators else "validator_unavailable"

    def catalog(self) -> list[dict]:
        """Detached JSON-compatible entries, sorted by identifier and numeric version."""
        return self._catalog(self._schemas)

    def _catalog(self, refs):
        entries = []
        for ref in sorted(refs, key=lambda key: (key.type_id, key.version)):
            if ref not in self._schemas:
                continue
            descriptor = self.get(ref)
            entry = {"type_id": ref.type_id, "version": ref.version,
                            "description": descriptor.description, "encoding": descriptor.encoding,
                            "validator_available": ref in self._validators}
            if descriptor.structure is not None:
                entry["structure"] = descriptor.structure.catalog_entry()
            entries.append(entry)
        return entries

    def register_validator(self, ref: SchemaRef, validator: Callable[[Snapshot | ExternalSnapshot], bool]) -> None:
        self.get(ref)
        if not callable(validator):
            raise TypeError("Expected a callable validator.")
        if self._validators.setdefault(ref, validator) is not validator:
            raise ValueError(f"A different validator is already registered for {ref}.")

    def validate(self, snapshot: Snapshot | ExternalSnapshot) -> ValidationStatus:
        if type(snapshot) not in (Snapshot, ExternalSnapshot):
            raise TypeError("Expected a Snapshot.")
        if snapshot.schema not in self._schemas:
            return ValidationStatus.UNKNOWN_SCHEMA
        validator = self._validators.get(snapshot.schema)
        if validator is None:
            return ValidationStatus.VALIDATOR_UNAVAILABLE
        try:
            result = validator(snapshot)
        except Exception:
            return ValidationStatus.VALIDATOR_ERROR
        if type(result) is not bool:
            return ValidationStatus.VALIDATOR_ERROR
        return ValidationStatus.VALID if result else ValidationStatus.INVALID
