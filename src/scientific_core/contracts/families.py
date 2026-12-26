"""Experimental SDK registry for host-approved, family-specific adapters."""

from dataclasses import asdict, dataclass
import json

from ..identity import SchemaRef
from ..identity.keys import _check_identifier
from ..revisions import Snapshot


@dataclass(frozen=True, order=True, slots=True)
class FamilyRef:
    family_id: str
    version: int

    def __post_init__(self):
        _check_identifier(self.family_id, "Family ID")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Expected a positive family contract version.")


@dataclass(frozen=True, order=True, slots=True)
class ExtensionDescriptor:
    family: FamilyRef
    provider_id: str
    implementation_id: str
    implementation_version: str
    capabilities: tuple[str, ...] = ()

    def __post_init__(self):
        if type(self.family) is not FamilyRef or type(self.capabilities) is not tuple:
            raise TypeError("Expected a family reference and immutable capabilities.")
        for value in (self.provider_id, self.implementation_id, self.implementation_version, *self.capabilities):
            _check_identifier(value, "Extension identifier")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("Duplicate extension capability.")
        object.__setattr__(self, "capabilities", tuple(sorted(self.capabilities)))

    def snapshot(self):
        """Portable evidence for inclusion in the caller's accepted transaction."""
        return Snapshot(SchemaRef("scientific-core.extension-descriptor", 1),
                        json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode())

    @classmethod
    def from_snapshot(cls, snapshot):
        if snapshot.schema != SchemaRef("scientific-core.extension-descriptor", 1):
            raise ValueError("Unsupported extension descriptor schema.")
        fields = json.loads(snapshot.payload)
        fields["family"] = FamilyRef(**fields["family"])
        if type(fields["capabilities"]) is not list:
            raise ValueError("Invalid capabilities.")
        fields["capabilities"] = tuple(fields["capabilities"])
        return cls(**fields)


class FamilyRegistry:
    def __init__(self):
        self._families = {}
        self._entries = {}

    def register_family(self, ref, conforms):
        """The host installs the family's own side-effect-free conformance predicate."""
        if type(ref) is not FamilyRef or not callable(conforms):
            raise TypeError("Expected a family reference and conformance predicate.")
        if self._families.setdefault(ref, conforms) is not conforms:
            raise ValueError("Conflicting family registration.")

    @staticmethod
    def _key(descriptor):
        return (descriptor.family, descriptor.provider_id, descriptor.implementation_id,
                descriptor.implementation_version)

    def register(self, descriptor, adapter):
        if type(descriptor) is not ExtensionDescriptor:
            raise TypeError("Expected an extension descriptor.")
        conforms = self._families[descriptor.family]
        key = self._key(descriptor)
        if key in self._entries:
            previous, impl = self._entries[key]
            if previous != descriptor or impl is not adapter:
                raise ValueError("Conflicting implementation for the same identity.")
            return
        if conforms(descriptor, adapter) is not True:
            raise ValueError("Adapter failed family conformance.")
        self._entries[key] = (descriptor, adapter)

    def discover(self, family=None, *, capability=None, requires=()):
        """Return descriptors in one exact family satisfying all requested capabilities."""
        if type(requires) is not tuple:
            raise TypeError("Expected an immutable tuple of capabilities.")
        required = requires if capability is None else (*requires, capability)
        for name in required:
            _check_identifier(name, "Capability")
        required = frozenset(required)
        descriptors = sorted(d for d, _ in self._entries.values())
        return tuple(d for d in descriptors
                     if (family is None or d.family == family)
                     and required.issubset(d.capabilities))

    def resolve(self, descriptor):
        registered, adapter = self._entries[self._key(descriptor)]
        if registered != descriptor:
            raise ValueError("Descriptor differs from registration.")
        return adapter

    def remove(self, descriptor):
        self.resolve(descriptor)
        del self._entries[self._key(descriptor)]

    def catalog(self):
        return {"families": [asdict(ref) for ref in sorted(self._families)],
                "implementations": [asdict(d) for d in self.discover()]}
