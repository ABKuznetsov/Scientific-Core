"""Pure validation against an immutable snapshot. No renderer imports or callbacks."""
from dataclasses import dataclass
import json

from ..contracts.families import ExtensionDescriptor, FamilyRef
from ..identity.keys import _check_identifier
from .descriptors import ComponentDescriptor


_MAX_BYTES = 1024 * 1024
_MAX_DEPTH = 128
_MAX_NODES = 4096
_NODE_FIELDS = {"type_id", "version", "instance_id", "properties", "children", "bindings", "lazy"}


class CompositionError(ValueError):
    """Stable diagnostic for a rejected composition, without property contents."""

    def __init__(self, code, path="$", instance_id=None):
        self.code = code
        self.path = path
        self.instance_id = instance_id
        super().__init__(f"{code} at {path}")


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CompositionError("duplicate_field")
    return result


def _invalid_constant(value):
    raise CompositionError("invalid_json")


def _read_json(payload, *, limit=_MAX_BYTES):
    if type(payload) not in (str, bytes):
        raise CompositionError("invalid_json")
    try:
        if len(payload) > limit or (type(payload) is str and len(payload.encode("utf-8")) > limit):
            raise CompositionError("size_limit")
        text = payload.decode("utf-8") if type(payload) is bytes else payload
        return json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
    except CompositionError:
        raise
    except (ValueError, RecursionError):
        raise CompositionError("invalid_json") from None


def _object(value):
    return type(value) is dict and all(type(k) is str for k in value)


def _identifier(name):
    try:
        _check_identifier(name, "Identifier")
        return True
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class PortBinding:
    name: str
    kind: str
    context: str | None = None
    instance: str | None = None
    port: str | None = None
    action: str | None = None
    event: str | None = None

    def _document(self, prefix):
        if self.context is not None:
            return {"context": self.context}
        if self.instance is not None:
            return {"instance": prefix + self.instance, "port": self.port}
        result = {"action": self.action}
        if self.event is not None:
            result["event"] = self.event
        return result


@dataclass(frozen=True, slots=True)
class PlannedComponent:
    instance_id: str
    descriptor: ComponentDescriptor
    properties: tuple[tuple[str, object], ...]
    bindings: tuple[PortBinding, ...]
    children: tuple["PlannedComponent", ...]
    implementation: ExtensionDescriptor | None
    lazy: bool

    @property
    def degraded(self):
        return self.implementation is None and self.descriptor.renderer == "optional"

    def _document(self, prefix):
        instance = prefix + self.instance_id
        _check_identifier(instance, "Prefixed instance")
        return {
            "type_id": self.descriptor.type_id, "version": self.descriptor.version,
            "instance_id": instance, "lazy": self.lazy,
            "properties": {k: list(v) if type(v) is tuple else v for k, v in self.properties},
            "bindings": {b.name: b._document(prefix) for b in self.bindings},
            "children": [child._document(prefix) for child in self.children],
        }


@dataclass(frozen=True, slots=True)
class CompositionPlan:
    root: PlannedComponent

    def walk(self):
        """Iterate in declaration order, parents before their children."""
        pending = [self.root]
        while pending:
            node = pending.pop()
            yield node
            pending.extend(reversed(node.children))

    def instantiate(self, prefix):
        """Return a detached, editable subtree. Revalidate after composing instances."""
        _check_identifier(prefix, "Instance prefix")
        return self.root._document(prefix + ".")

    def encode(self):
        """Portable input for revalidation, with defaults and no selected implementation."""
        doc = {"format": 1, "root": self.root._document("")}
        # A small input can repeat the same large default in many nodes.
        encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        result = bytearray()
        for part in encoder.iterencode(doc):
            result.extend(part.encode("utf-8"))
            if len(result) > _MAX_BYTES:
                raise CompositionError("size_limit")
        return bytes(result)


@dataclass(frozen=True, slots=True)
class _Node:
    instance: str
    path: str
    descriptor: ComponentDescriptor
    renderer: ExtensionDescriptor | None
    properties: tuple
    bindings: dict
    children: tuple
    lazy: bool


def _properties(descriptor, props, count, path, instance):
    if not _object(props):
        raise CompositionError("property", path, instance)
    unknown = props.keys() - {p.name for p in descriptor.properties}
    if unknown:
        name = min(unknown)
        raise CompositionError("property", path + "." + name if _identifier(name) else path, instance)
    values = []
    for spec in descriptor.properties:
        try:
            value = spec.check(props.get(spec.name, spec.default), count)
        except ValueError:
            raise CompositionError("property", f"{path}.{spec.name}", instance) from None
        values.append((spec.name, value))
    return tuple(values)


def _tree(root, catalog):
    types = {c.family: c for c in catalog.components}
    renderers = {r.family: r for r in catalog.renderers}
    capabilities = set(catalog.capabilities)
    visiting = set()
    seen = set()
    nodes = {}

    def visit(data, path, depth, allowed):
        if not _object(data):
            raise CompositionError("node", path)
        instance = data.get("instance_id")
        if not _identifier(instance):
            raise CompositionError("instance_id", path + ".instance_id")
        if id(data) in visiting:
            raise CompositionError("cycle", path, instance)
        if instance in seen:
            raise CompositionError("duplicate_instance", path, instance)
        if depth > _MAX_DEPTH:
            raise CompositionError("depth_limit", path, instance)
        if len(seen) >= _MAX_NODES:
            raise CompositionError("node_limit", path, instance)
        seen.add(instance)
        visiting.add(id(data))
        children = data.get("children", [])
        lazy = data.get("lazy", False)
        if (data.keys() - _NODE_FIELDS or type(children) is not list or type(lazy) is not bool
                or not _identifier(data.get("type_id")) or type(data.get("version")) is not int
                or data["version"] < 1):
            raise CompositionError("node", path, instance)
        family = FamilyRef(data["type_id"], data["version"])
        desc = types.get(family)
        if desc is None:
            raise CompositionError("unknown_component", path, instance)
        if allowed and family not in allowed:
            raise CompositionError("child_type", path, instance)
        if not desc.min_children <= len(children) <= desc.max_children:
            raise CompositionError("child_count", path + ".children", instance)
        if not capabilities.issuperset(desc.requirements):
            raise CompositionError("requirement", path, instance)
        renderer = renderers.get(family)
        if desc.renderer == "required" and renderer is None:
            raise CompositionError("missing_renderer", path, instance)
        props = _properties(desc, data.get("properties", {}), len(children), path + ".properties", instance)
        child_ids = tuple(visit(child, f"{path}.children[{i}]", depth + 1, desc.allowed_children)
                          for i, child in enumerate(children))
        visiting.remove(id(data))
        nodes[instance] = _Node(instance, path, desc, renderer, props, data.get("bindings", {}), child_ids, lazy)
        return instance

    visit(root, "$.root", 1, ())
    return nodes


def _bindings(node, nodes, contexts, actions):
    path = node.path + ".bindings"
    supplied = node.bindings
    targets = node.descriptor.inputs + node.descriptor.actions
    if not _object(supplied):
        raise CompositionError("binding", path, node.instance)
    unknown = supplied.keys() - {p.name for p in targets}
    if unknown:
        name = min(unknown)
        raise CompositionError("unknown_binding", path + "." + name if _identifier(name) else path, node.instance)
    for target in targets:
        name = target.name
        location = path + "." + name
        if name not in supplied:
            if target.required:
                raise CompositionError("missing_binding", location, node.instance)
            continue
        link = supplied[name]
        if not _object(link) or not all(_identifier(v) for v in link.values()):
            raise CompositionError("binding", location, node.instance)
        if target.kind == "action":
            if set(link) not in ({"action"}, {"action", "event"}):
                raise CompositionError("binding", location, node.instance)
            action = actions.get(link["action"])
            if action is None:
                raise CompositionError("unknown_action", location, node.instance)
            if action.parameters != target.schema:
                raise CompositionError("action_schema", location, node.instance)
            if "event" in link:
                event = next((e for e in node.descriptor.events if e.name == link["event"]), None)
                if event is None:
                    raise CompositionError("unknown_event", location, node.instance)
                if event.schema != target.schema:
                    raise CompositionError("action_schema", location, node.instance)
        else:
            if set(link) == {"context"}:
                source = contexts.get(link["context"])
                if source is None:
                    raise CompositionError("unknown_context", location, node.instance)
            elif set(link) == {"instance", "port"}:
                producer = nodes.get(link["instance"])
                if producer is None:
                    raise CompositionError("unknown_instance", location, node.instance)
                ports = producer.descriptor.outputs + producer.descriptor.events
                source = next((p for p in ports if p.name == link["port"]), None)
                if source is None:
                    raise CompositionError("unknown_output", location, node.instance)
                if producer.descriptor.renderer == "optional" and producer.renderer is None:
                    raise CompositionError("unavailable_output", location, node.instance)
            else:
                raise CompositionError("binding", location, node.instance)
            if not target.accepts(source):
                raise CompositionError("incompatible_port", location, node.instance)
        yield PortBinding(name, target.kind, **link)


def _compile(document, catalog):
    if type(document) is not dict:
        document = _read_json(document)
    if (not _object(document) or set(document) != {"format", "root"}
            or type(document["format"]) is not int or document["format"] != 1):
        raise CompositionError("format")
    # First collect the entire identity space. A source may follow its consumers.
    nodes = _tree(document["root"], catalog)
    contexts = {c.name: c for c in catalog.contexts}
    actions = {a.action_id: a for a in catalog.actions}
    plans = {}
    # Children entered the mapping before their parents.
    for node in nodes.values():
        bindings = tuple(_bindings(node, nodes, contexts, actions))
        plans[node.instance] = PlannedComponent(
            node.instance, node.descriptor, node.properties, bindings,
            tuple(plans[c] for c in node.children), node.renderer, node.lazy)
    plan = CompositionPlan(plans[document["root"]["instance_id"]])
    plan.encode()  # A published plan must fit the same limit on reload.
    return plan
