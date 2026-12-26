"""Registration of schema-specific components and rendering adapters."""

from dataclasses import dataclass

from ..identity import SchemaRef
from ..identity.keys import _check_identifier
from .descriptors import ComponentDescriptor, ComponentPort, PropertySpec
from .composition import CompositionError, CompositionPlan, PlannedComponent, PortBinding
from .catalog import CompositionCatalog, CompositionRegistry
from .interaction import InteractionContext, PageRequest, SelectionError, SelectionState, SelectionView
from .plots import PlotFrame, PlotModel, PlotOverlay, PlotPick, PlotRepaint, PlotViewport, plot_component
from .navigation import NavigationResult, PlotNavigation
from .scene import SceneFrame, SceneInstance, SceneModel, SceneView, scene_component
from .scene_navigation import SceneNavigation


@dataclass(frozen=True, slots=True)
class Component:
    component_id: str
    schema: SchemaRef
    renderer: str

    def __post_init__(self):
        _check_identifier(self.component_id, "Component ID")
        _check_identifier(self.renderer, "Renderer ID")
        if type(self.schema) is not SchemaRef:
            raise TypeError("Expected a schema.")


class Presentation:
    def __init__(self):
        self._renderers = {}
        self._components = {}
        self._placements = {}

    def place(self, location, action_id, actions):
        """Contribute a registered action to a named menu, toolbar or other surface."""
        _check_identifier(location, "Placement ID")
        if action_id not in {row["action_id"] for row in actions.catalog()}:
            raise KeyError(action_id)
        self._placements.setdefault(location, {})[action_id] = None

    def placements(self):
        return {key: list(self._placements[key]) for key in sorted(self._placements)}


    def register_renderer(self, renderer_id, render):
        _check_identifier(renderer_id, "Renderer ID")
        if not callable(render):
            raise TypeError("Expected a renderer.")
        if self._renderers.setdefault(renderer_id, render) is not render:
            raise ValueError("Conflicting renderer.")

    def register(self, component):
        if type(component) is not Component:
            raise TypeError("Expected a component.")
        if self._components.setdefault(component.component_id, component) != component:
            raise ValueError("Conflicting component.")

    def discover(self, schema):
        return tuple(c for c in self._components.values() if c.schema == schema and c.renderer in self._renderers)

    def render(self, component_id, snapshot):
        component = self._components[component_id]
        if component.schema != snapshot.schema:
            raise ValueError("Incompatible component schema.")
        return self._renderers[component.renderer](component, snapshot)

    def catalog(self):
        return [{"component_id": c.component_id, "renderer": c.renderer,
                 "schema": {"type_id": c.schema.type_id, "version": c.schema.version},
                 "available": c.renderer in self._renderers}
                for c in sorted(self._components.values(), key=lambda c: c.component_id)]
