"""Host catalog and a data-only snapshot for offline authors."""
from dataclasses import asdict, dataclass, fields
import json

from ..commands.actions import Action
from ..contracts.families import ExtensionDescriptor, FamilyRef
from ..identity import SchemaRef
from .descriptors import ComponentDescriptor, ComponentPort, PropertySpec, _identifiers, _unique
from .composition import _compile, _read_json


_CATALOG_BYTES = 8 * 1024 * 1024


def _fields(cls, item):
    if type(item) is not dict or set(item) != {f.name for f in fields(cls)}:
        raise ValueError(f"Malformed {cls.__name__} in composition catalog.")
    return dict(item)


def _items(values, load):
    if type(values) is not list:
        raise ValueError("Expected a catalog list.")
    return tuple(load(value) for value in values)


def _schema(value):
    return None if value is None else SchemaRef(**_fields(SchemaRef, value))


def _port(item):
    data = _fields(ComponentPort, item)
    for name in ("schema", "request"):
        data[name] = _schema(data[name])
    return ComponentPort(**data)


def _property(item):
    data = _fields(PropertySpec, item)
    data["choices"] = _items(data["choices"], lambda v: v)
    return PropertySpec(**data)


def _family(item):
    return FamilyRef(**_fields(FamilyRef, item))


def _component(item):
    data = _fields(ComponentDescriptor, item)
    for name in ("inputs", "outputs", "events", "actions"):
        data[name] = _items(data[name], _port)
    data["properties"] = _items(data["properties"], _property)
    data["allowed_children"] = _items(data["allowed_children"], _family)
    data["requirements"] = _items(data["requirements"], lambda v: v)
    return ComponentDescriptor(**data)


def _renderer(item):
    data = _fields(ExtensionDescriptor, item)
    data["family"] = _family(data["family"])
    data["capabilities"] = _items(data["capabilities"], lambda v: v)
    return ExtensionDescriptor(**data)


def _action(item):
    data = _fields(Action, item)
    data["parameters"] = _schema(data["parameters"])
    return Action(**data)


@dataclass(frozen=True, slots=True)
class CompositionCatalog:
    """Descriptive snapshot only. Revalidate against the host before use."""
    components: tuple[ComponentDescriptor, ...]
    renderers: tuple[ExtensionDescriptor, ...]
    contexts: tuple[ComponentPort, ...]
    actions: tuple[Action, ...]
    capabilities: tuple[str, ...]

    def __post_init__(self):
        _unique(self.components, ComponentDescriptor, lambda d: d.family)
        _unique(self.renderers, ExtensionDescriptor, lambda d: d.family)
        _unique(self.contexts, ComponentPort, lambda p: p.name)
        _unique(self.actions, Action, lambda a: a.action_id)
        _identifiers(self.capabilities)
        if any(p.kind == "action" for p in self.contexts):
            raise ValueError("Expose actions through the action registry.")
        targets = {c.family for c in self.components if c.renderer != "none"}
        if any(r.family not in targets for r in self.renderers):
            raise ValueError("Unexpected renderer in composition catalog.")

    def encode(self):
        return json.dumps({"format": 1, **asdict(self)}, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")

    @classmethod
    def decode(cls, payload):
        data = _read_json(payload, limit=_CATALOG_BYTES)
        if type(data) is not dict or type(data.get("format")) is not int or data.pop("format") != 1:
            raise ValueError("Unsupported composition catalog format.")
        _fields(cls, data)
        return cls(_items(data["components"], _component), _items(data["renderers"], _renderer),
                   _items(data["contexts"], _port), _items(data["actions"], _action),
                   _items(data["capabilities"], lambda v: v))

    def validate(self, document):
        return _compile(document, self)


class CompositionRegistry:
    """One trusted host's declarations. Implementations stay in its FamilyRegistry."""

    def __init__(self, schemas, families, actions):
        self._schemas = schemas
        self._families = families
        self._actions = actions
        self._components = {}
        self._contexts = {}
        self._allowed = set()
        self._renderers = {}
        self._capabilities = ()

    def _check_port(self, port):
        for ref in (port.schema, port.request):
            if ref is not None:
                self._schemas.get(ref)

    def register(self, descriptor):
        if type(descriptor) is not ComponentDescriptor:
            raise TypeError("Expected a component descriptor.")
        for port in descriptor.inputs + descriptor.outputs + descriptor.actions + descriptor.events:
            self._check_port(port)
        if self._components.setdefault(descriptor.family, descriptor) != descriptor:
            raise ValueError("Conflicting component contract.")

    def context(self, port):
        if type(port) is not ComponentPort or port.kind == "action":
            raise ValueError("Expected a non-action context port.")
        self._check_port(port)
        if self._contexts.setdefault(port.name, port) != port:
            raise ValueError("Conflicting context declaration.")

    def allow_action(self, action_id):
        if action_id not in {a["action_id"] for a in self._actions.catalog()}:
            raise KeyError(action_id)
        self._allowed.add(action_id)

    def disallow_action(self, action_id):
        """Withdraw a target from future plans without changing the action registry."""
        self._allowed.discard(action_id)

    def set_capabilities(self, names):
        if type(names) not in (tuple, list):
            raise TypeError("Expected capability names.")
        _identifiers(tuple(names))
        self._capabilities = tuple(sorted(names))

    def select(self, extension):
        if type(extension) is not ExtensionDescriptor:
            raise TypeError("Expected an extension descriptor.")
        if self._components[extension.family].renderer == "none":
            raise ValueError("This component does not use a renderer.")
        self._families.resolve(extension)
        self._renderers[extension.family] = extension

    def snapshot(self):
        live = set(self._families.discover())
        return CompositionCatalog(
            tuple(self._components[k] for k in sorted(self._components)),
            tuple(r for k, r in sorted(self._renderers.items()) if r in live),
            tuple(self._contexts[k] for k in sorted(self._contexts)),
            tuple(_action(a) for a in self._actions.catalog() if a["action_id"] in self._allowed),
            self._capabilities,
        )

    def catalog(self):
        return json.loads(self.snapshot().encode())

    def validate(self, document):
        return self.snapshot().validate(document)
