"""Per-user panel order and data bindings, stored separately from project data."""

from dataclasses import asdict, dataclass, replace
import json

from ..identity import NamespaceId, ObjectId, ProjectRevision, RevisionId, RevisionRef
from ..identity.keys import _check_identifier


@dataclass(frozen=True, slots=True)
class Panel:
    panel_id: str
    component_id: str
    region: str
    object_id: ObjectId
    pinned: RevisionId | None = None
    actions: tuple[str, ...] = ()

    def __post_init__(self):
        for value in (self.panel_id, self.component_id, self.region):
            _check_identifier(value, "Panel field")
        if type(self.object_id) is not ObjectId or (self.pinned is not None and type(self.pinned) is not RevisionId):
            raise TypeError("Invalid panel binding.")
        if type(self.actions) is not tuple:
            raise TypeError("Expected immutable action IDs.")
        for action in self.actions:
            _check_identifier(action, "Action ID")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("Duplicate panel action.")


@dataclass(frozen=True, slots=True)
class Workspace:
    project_id: str
    panels: tuple[Panel, ...] = ()

    def __post_init__(self):
        _check_identifier(self.project_id, "Project ID")
        if type(self.panels) is not tuple or any(type(p) is not Panel for p in self.panels):
            raise TypeError("Expected immutable panels.")
        if len({p.panel_id for p in self.panels}) != len(self.panels):
            raise ValueError("Duplicate panel ID.")

    def panel(self, panel_id):
        for panel in self.panels:
            if panel.panel_id == panel_id:
                return panel
        raise KeyError(panel_id)

    def move(self, panel_id, region, index):
        panel = replace(self.panel(panel_id), region=region)
        others = [p for p in self.panels if p.panel_id != panel_id]
        if type(index) is not int or not 0 <= index <= len(others):
            raise ValueError("Invalid placement index.")
        others.insert(index, panel)
        return replace(self, panels=tuple(others))

    def render(self, app, panel_id):
        panel = self.panel(panel_id)
        state = app.store.current(self.project_id)
        if panel.pinned is None:
            ref = next((r for r in state.refs if r.object_id == panel.object_id), None)
            if ref is None:
                raise KeyError(panel.object_id)
        else:
            ref = RevisionRef(panel.object_id, panel.pinned)
        return app.presentation.render(panel.component_id, app.store.revisions.get(ref).snapshot)

    def _check_action(self, panel_id, action_id, expected):
        if type(expected) is not ProjectRevision:
            raise TypeError("Expected a project revision.")
        if action_id not in self.panel(panel_id).actions or expected.project_id != self.project_id:
            raise ValueError("Action unavailable for this panel or project.")

    def invoke(self, app, panel_id, action_id, command_id, expected, parameters=None):
        from ..sdk.projects import ProjectSession
        self._check_action(panel_id, action_id, expected)
        if isinstance(app, ProjectSession):
            return app.invoke(action_id, command_id, expected, parameters)
        return app.actions.invoke(action_id, command_id, expected, parameters)

    def start_action(self, project, panel_id, action_id, command_id, expected, parameters=None, *,
                     host=None, limits=None, slots=1, memory_bytes=0, timeout=None):
        """Check the panel binding before requesting the project's managed action."""
        from ..sdk.projects import ProjectSession
        if not isinstance(project, ProjectSession):
            raise TypeError("Background actions require a project session.")
        self._check_action(panel_id, action_id, expected)
        return project.start_action(action_id, command_id, expected, parameters, host=host, limits=limits,
                                    slots=slots, memory_bytes=memory_bytes, timeout=timeout)

    def encode(self):
        return json.dumps({"format": 1, **asdict(self)}, separators=(",", ":")).encode()

    @classmethod
    def decode(cls, payload):
        def unique(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("Duplicate workspace field.")
            return obj
        doc = json.loads(payload, object_pairs_hook=unique)
        if (type(doc) is not dict or set(doc) != {"format", "project_id", "panels"}
                or type(doc["format"]) is not int or doc["format"] != 1 or type(doc["panels"]) is not list):
            raise ValueError("Invalid workspace document.")
        panels = []
        for item in doc["panels"]:
            if type(item) is not dict or set(item) != {"panel_id", "component_id", "region", "object_id", "pinned", "actions"}:
                raise ValueError("Invalid panel fields.")
            if type(item["actions"]) is not list:
                raise ValueError("Invalid actions.")
            obj = dict(item["object_id"])
            if obj.get("namespace") is not None:
                obj["namespace"] = NamespaceId(**obj["namespace"])
            panels.append(Panel(item["panel_id"], item["component_id"], item["region"], ObjectId(**obj),
                                None if item["pinned"] is None else RevisionId(**item["pinned"]), tuple(item["actions"])))
        return cls(doc["project_id"], tuple(panels))
