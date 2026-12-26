"""UI declarations. Component types and data schemas have independent versions."""
from dataclasses import dataclass
from math import isfinite

from ..contracts.families import FamilyRef
from ..identity import SchemaRef
from ..identity.keys import _check_identifier


def _unique(items, kind, key):
    if type(items) is not tuple or any(type(item) is not kind for item in items):
        raise TypeError(f"Expected a tuple of {kind.__name__} values.")
    if len({key(item) for item in items}) != len(items):
        raise ValueError(f"Duplicate {kind.__name__} identifier.")


def _identifiers(values):
    _unique(values, str, lambda s: s)
    for name in values:
        _check_identifier(name, "Capability")


def _number(value):
    if type(value) is int:
        # Match the interpreter's integer limit when a caller skips the JSON parser.
        str(value)
        return True
    return type(value) is float and isfinite(value)


@dataclass(frozen=True, slots=True)
class PropertySpec:
    """A missing default makes the property mandatory. Weights follow the children."""
    name: str
    kind: str
    default: object = None
    choices: tuple = ()
    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self):
        _check_identifier(self.name, "Property")
        if self.kind not in ("bool", "int", "float", "str", "weights"):
            raise ValueError("Unknown property type.")
        for bound in (self.minimum, self.maximum):
            if bound is not None and (self.kind not in ("int", "float") or not _number(bound)):
                raise ValueError("Invalid property bound.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("Inverted property bounds.")
        if type(self.choices) is not tuple:
            raise TypeError("Expected immutable choices.")
        if self.kind == "weights" and (self.default is not None or self.choices):
            raise ValueError("Supply weights per instance.")
        for value in self.choices:
            self.check(value, 0)
        if self.default is not None:
            self.check(self.default, 0)

    def check(self, value, child_count):
        if self.kind == "weights":
            if (type(value) is not list or len(value) != child_count or not value
                    or any(not _number(n) or n <= 0 for n in value)):
                raise ValueError("Expected one positive weight per child.")
            return tuple(value)
        if type(value) is not {"bool": bool, "int": int, "float": float, "str": str}[self.kind]:
            raise ValueError("Wrong property type.")
        if self.kind in ("int", "float") and not _number(value):
            raise ValueError("Nonfinite property.")
        if type(value) is str:
            value.encode("utf-8")
        if ((self.minimum is not None and value < self.minimum)
                or (self.maximum is not None and value > self.maximum)
                or (self.choices and value not in self.choices)):
            raise ValueError("Property outside its constraints.")
        return value


@dataclass(frozen=True, slots=True)
class ComponentPort:
    """One named endpoint. A query declares the result schema and a request schema."""
    name: str
    kind: str
    schema: SchemaRef | None = None
    request: SchemaRef | None = None
    required: bool = True

    def __post_init__(self):
        _check_identifier(self.name, "Port")
        if self.kind not in ("data", "state", "event", "action", "query"):
            raise ValueError("Unknown port kind.")
        if self.schema is None:
            if self.kind not in ("action", "event"):
                raise ValueError("Expected a port schema.")
        elif type(self.schema) is not SchemaRef:
            raise TypeError("Expected an exact port schema.")
        if self.kind == "query":
            if type(self.request) is not SchemaRef:
                raise ValueError("Expected a query request schema.")
        elif self.request is not None:
            raise ValueError("Only query ports accept request schemas.")
        if type(self.required) is not bool:
            raise TypeError("Expected a boolean required flag.")

    def accepts(self, other):
        return (self.kind, self.schema, self.request) == (other.kind, other.schema, other.request)


@dataclass(frozen=True, slots=True)
class ComponentDescriptor:
    """A host-declared contract, independent of any renderer or instance."""
    type_id: str
    version: int
    description: str = ""
    properties: tuple[PropertySpec, ...] = ()
    inputs: tuple[ComponentPort, ...] = ()
    outputs: tuple[ComponentPort, ...] = ()
    actions: tuple[ComponentPort, ...] = ()
    events: tuple[ComponentPort, ...] = ()
    min_children: int = 0
    max_children: int = 0
    allowed_children: tuple[FamilyRef, ...] = ()
    requirements: tuple[str, ...] = ()
    renderer: str = "required"

    @property
    def family(self):
        return FamilyRef(self.type_id, self.version)

    def __post_init__(self):
        FamilyRef(self.type_id, self.version)
        if type(self.description) is not str or self.renderer not in ("required", "optional", "none"):
            raise ValueError("Invalid component description or renderer policy.")
        if (type(self.min_children) is not int or type(self.max_children) is not int
                or not 0 <= self.min_children <= self.max_children):
            raise ValueError("Invalid child cardinality.")
        _unique(self.allowed_children, FamilyRef, lambda ref: ref)
        _identifiers(self.requirements)
        _unique(self.properties, PropertySpec, lambda p: p.name)
        for ports, allowed in ((self.inputs, ("data", "state", "query", "event")),
                               (self.outputs, ("data", "state", "query")),
                               (self.events, ("event",)), (self.actions, ("action",))):
            _unique(ports, ComponentPort, lambda p: p.name)
            if any(port.kind not in allowed for port in ports):
                raise ValueError("Port kind incompatible with its direction.")
        _unique(self.inputs + self.actions, ComponentPort, lambda p: p.name)
        _unique(self.outputs + self.events, ComponentPort, lambda p: p.name)
