"""Version 1 adaptive event codec. No callbacks, permissions or handles on disk."""
from base64 import b64encode
from dataclasses import dataclass, fields, replace
import re
from types import MappingProxyType

from ..commands.checkpoint import _pack, _unpack, _canonical
from ..identity import ContractRef, ProjectRevision
from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..provenance import Binding
from ..registry import Capability
from ..release import Release
from ..resources import Resources
from .incremental import Calculation
from .plan import PlanDecision, PlanLimits, PlanState, PlanStep, _Plan
from .quality import Control, OutputGoal, Strategy, prepare_quality
from .scientific import FromOutput


@dataclass(frozen=True, slots=True)
class Event:
    workflow_id: str
    instance: str
    generation: int
    revision: ProjectRevision
    kind: str
    payload: object

    @property
    def key(self):
        return self.revision.project_id, self.workflow_id

    @property
    def receipt(self):
        if self.kind in ("accept_group", "store_result", "review"):
            return self.payload[0]
        return self.payload


_CLASSES = {cls.__name__: cls for cls in (
    Event, PlanStep, PlanDecision, PlanLimits, Resources, Calculation, FromOutput, Selection, Capability,
    OutputGoal, Control, Strategy)}


def _encode(value, *, binary=False):
    if type(value) is tuple:
        return [_encode(item, binary=binary) for item in value]
    if type(value) in _CLASSES.values():
        return {type(value).__name__: {f.name: _encode(getattr(value, f.name), binary=binary)
                                       for f in fields(value)}}
    if type(value) in (bool, float):
        return value
    return _pack(value, binary=binary)


def _decode(value):
    if type(value) is list:
        return tuple(_decode(item) for item in value)
    if type(value) is dict and len(value) == 1:
        name, attrs = next(iter(value.items()))
        if name in _CLASSES:
            if type(attrs) is not dict:
                raise ValueError("Invalid plan fields.")
            return _CLASSES[name](**{key: _decode(item) for key, item in attrs.items()})
    return _unpack(value)


def _pins(steps, pairs, store):
    if type(steps) is not tuple or type(pairs) is not tuple or len(steps) != len(pairs):
        raise ValueError("Missing step descriptors.")
    pins = {}
    for step, pair in zip(steps, pairs):
        if type(step) is not PlanStep:
            raise ValueError("Invalid plan step.")
        calc = step.calculation
        selection = calc.selection
        digest, releases = pair
        if (type(selection.capability) is not Capability or type(selection.release) is not Release
                or selection.capability.provider_id != selection.release.provider_id
                or type(releases) is not tuple or any(type(r) is not Release for r in releases)
                or selection.release not in releases or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("Invalid selection pin.")
        for item in calc.inputs:
            if type(item) is Binding:
                store.revisions.get(item.ref)
            elif type(item) is not FromOutput:
                raise ValueError("An input was not pinned.")
        pins[step.name] = pair
    return pins


def prepare(app, event, change=None):
    """Same reducer on the live owner and on private replay."""
    if type(event) is not Event or type(event.revision) is not ProjectRevision:
        raise ValueError("Invalid adaptive event.")
    _check_identifier(event.workflow_id, "Workflow ID")
    if type(event.generation) is not int or not re.fullmatch("[0-9a-f]{32}", event.instance):
        raise ValueError("Invalid adaptive identity.")
    app.store.get(event.revision)
    previous = app._plans.get(event.key)
    payload = event.payload
    if previous is None:
        if event.kind != "create" or event.generation != 0:
            raise ValueError("Expected initial adaptive event.")
        rule, limits, steps, pairs = payload
        if type(rule) is not ContractRef or type(limits) is not PlanLimits:
            raise ValueError("Invalid rule or limits.")
        pins = _pins(steps, pairs, app.store)
        state = PlanState(event.workflow_id, rule, event.revision, limits, steps, MappingProxyType({}))
        return _Plan(event.instance, 0, state, pins).validate()
    if (previous.instance != event.instance or event.generation != previous.generation + 1
            or previous.state.revision != event.revision):
        raise ValueError("Discontinuous adaptive workflow.")
    report = previous.state.quality
    if report is not None and report.pending is not None:
        if event.kind in ("cancel", "discard"):
            result = previous.transition(event.kind, payload, change)
            return replace(result, state=replace(result.state, quality=replace(report, pending=None)))
        if event.kind not in ("begin", "retry", "review"):
            raise ValueError("Pending output checks require refine, retry, discard or cancel.")
    if event.kind == "choose":
        _, strategy, _, pair = payload
        pins = _pins((strategy.step,), (pair,), app.store)
        return prepare_quality(previous, event, change, pins)
    if event.kind in ("review", "stop_refinement"):
        return prepare_quality(previous, event, change)
    if event.kind == "edit":
        token, decision, pairs = payload
        if type(decision) is not PlanDecision:
            raise ValueError("Invalid plan decision.")
        payload = token, decision, _pins(decision.add + decision.replace, pairs, app.store)
    if event.kind in ("save_state", "store_result", "reuse"):
        from .reuse import prepare_cache
        return prepare_cache(app, previous, event, change)
    return previous.transition(event.kind, payload, change)


def encode(event):
    return [1, _encode(event, binary=True)]


def _matches(raw, expected):
    """Compare the typed round trip without reassembling large JSON or base64 strings."""
    if type(expected) is bytes and type(raw) is str:
        return b64encode(expected).decode("ascii") == raw
    if type(raw) is not type(expected):
        return False
    if type(raw) is dict:
        return raw.keys() == expected.keys() and all(_matches(raw[k], v) for k, v in expected.items())
    if type(raw) is list:
        return len(raw) == len(expected) and all(_matches(a, b) for a, b in zip(raw, expected))
    if type(raw) is float:
        return _canonical(raw) == _canonical(expected)
    return raw == expected


def record(app, key, candidate, raw):
    app._plan_events.append(raw)
    app._plans[key] = candidate
    if candidate.cache_event is not None:
        source = candidate.cache_event
        app._workflow_sources[source.command] = source


def verify_receipts(app):
    """Check the reverse link too, including a missing final completion event."""
    published = set()
    for _, body in app._plan_events:
        event = body["Event"]
        if event["kind"] in ("begin", "retry", "fork"):
            command = f"sc.plan.{event['instance']}.{event['generation']}"
            if command in app.commands._accepted:
                published.add(command)
        elif event["kind"] == "accept":
            published.discard(event["payload"])
        elif event["kind"] in ("accept_group", "store_result", "review"):
            published.discard(event["payload"][0])
    if published:
        raise ValueError("Invalid adaptive history. Unmatched step receipt.")


_BASE = object()


def restore_event(app, raw, *, last_command=_BASE):
    try:
        version, body = raw
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported plan event.")
        event = _decode(body)
        if type(event) is not Event or not _matches(raw, encode(event)):
            raise ValueError("Invalid plan event.")
        change = None
        if event.kind in ("accept", "accept_group", "store_result", "review"):
            if last_command is not _BASE and (last_command is None or last_command != event.receipt):
                raise ValueError("Missing command in adaptive delta.")
            change = app.commands.accepted_change(event.receipt)
        candidate = prepare(app, event, change)
        record(app, event.key, candidate, raw)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, StopIteration) as error:
        raise ValueError("Invalid adaptive history.") from error
