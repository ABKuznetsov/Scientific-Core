"""Experimental, opt-in reuse of accepted results for one deterministic local method."""
from collections import OrderedDict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from uuid import uuid4

from ..identity import ContentFingerprint, RevisionId
from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..project import ProjectConflict
from ..provenance import ExecutionDetails
from ..revisions import ExternalSnapshot, ObjectRevision
from . import ExecutionOutcome, InvocationResult, ValidationPolicy, _ResultView


REUSE_BACKEND = "scientific-core.result-reuse"
_RESULT_LAYOUT = "external-result-layout-v1:"


def _layout_tags(run):
    if run.details is None:
        return ()
    return tuple(s for s in run.details.reasons if s.startswith(_RESULT_LAYOUT))


def _output_layout(app, change):
    """Include side revisions in the same edit. Storage paths and codecs are irrelevant."""
    from ..data import ArrayCatalog
    catalog = app.runtime.resolver
    external = [r.ref for r in change.revisions if isinstance(r.snapshot, ExternalSnapshot)]
    if not external:
        return None
    layout = None
    if isinstance(catalog, ArrayCatalog):
        layout = catalog._basis(external, _ResultView(app.store.revisions, change.revisions))
    return _RESULT_LAYOUT + (layout or "untyped")


def _finish_reusable(app, result):
    """Record the validated output layout on a new, reusable computation."""
    catalog = app.runtime.resolver
    change = app.runtime.finish(result)
    tag = _output_layout(app, change)
    if _layout_tags(change.run):
        raise ValueError("Reserved output layout marker.")
    if tag is None:
        return change
    if app.runtime.resolver is not catalog:
        raise ProjectConflict("Storage changed while validating external outputs.")
    details = change.run.details or ExecutionDetails()
    details = replace(details, reasons=(*details.reasons, tag))
    return replace(change, run=replace(change.run, details=details))


def _has_output_proof(change):
    """Older external results remain readable, but cannot establish a cache entry."""
    return bool(_layout_tags(change.run)) or not any(
        isinstance(r.snapshot, ExternalSnapshot) for r in change.revisions)


def _check_outputs(app, change):
    if change.run is not None and (tags := _layout_tags(change.run)):
        if tags != (_output_layout(app, change),):
            raise ProjectConflict("External result layout changed since computation.")


def _snapshot_identity(snapshot):
    if snapshot is None:
        return None
    return [asdict(snapshot.schema), asdict(snapshot.fingerprint)]


def _input_layout(app, inputs):
    from ..data import ArrayCatalog
    catalog = app.runtime.resolver
    if isinstance(catalog, ArrayCatalog):
        return catalog._basis((b.ref for b in inputs), app.store.revisions)


def _fingerprint(request, releases, environment, layout):
    document = {
        "version": 1, "project": request.expected.project_id, "selection": asdict(request.selection),
        "releases": [asdict(release) for release in releases], "environment": asdict(environment),
        "inputs": [[role, asdict(rev.ref), _snapshot_identity(rev.snapshot)] for role, rev in request.values],
        "parameters": _snapshot_identity(request.data.parameters),
        "requested": _snapshot_identity(request.requested_parameters), "validation": request.validation.value,
    }
    if layout is not None:
        document["arrays"] = layout
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


class ReusableMethod:
    """Single-writer host scope. Own one instance per project, participant and exact deterministic selection."""

    def __init__(self, app, project_id, selection, *, max_entries=128):
        _check_identifier(project_id, "Project ID")
        if type(selection) is not Selection or type(max_entries) is not int or max_entries < 1:
            raise ValueError("Expected an exact method selection and positive index capacity.")
        self._app = app
        self._project = project_id
        self._selection = selection
        self._capacity = max_entries
        self._entries = OrderedDict()

    def clear(self):
        self._entries.clear()

    def prepare(self, command_id, run_id, inputs, parameters, *, environment,
                requested_parameters=None, validation=ValidationPolicy.AVAILABLE):
        """Return a preview. On acceptance use command_id so later calls can locate its receipt."""
        _check_identifier(command_id, "Command ID")
        _check_identifier(run_id, "Run ID")
        if type(environment) is not ContentFingerprint:
            raise TypeError("Expected an explicit environment fingerprint.")
        app = self._app
        request = app.runtime.capture(self._project, run_id, self._selection, inputs, parameters,
                                      requested_parameters=requested_parameters, validation=validation)
        releases = app.plugins.active_releases()
        layout = _input_layout(app, request.data.inputs)
        key = _fingerprint(request, releases, environment, layout)

        def verify(change):
            # A validator can change authority or the active catalogue. A
            # preview is already a disclosure, even before command acceptance.
            with app.permissions._lock:
                app.runtime._require_open()
                app._check_grants(change)
                if (app.plugins.active_releases() != releases or
                        app.plugins.resolve(request.selection) is not request.handler or
                        _input_layout(app, request.data.inputs) != layout or
                        app.store.current(self._project).revision != request.expected):
                    raise ProjectConflict("Computation changed during preparation.")
            return change

        marker = "computation-sha256:" + key
        entry = self._entries.get(key)
        if entry is not None:
            previous_command, previous_run, handler = entry
            source = app.commands.accepted_change(previous_command)
            if (handler is request.handler and source is not None and source.expected.project_id == self._project
                    and source.run is not None and source.run.run_id == previous_run and source.run.details
                    and marker in source.run.details.reasons and _has_output_proof(source)):
                change = verify(self._reuse(request, source, marker))
                self._entries.move_to_end(key)
                return change

        change = verify(_finish_reusable(app, request.execute()))
        details = change.run.details or ExecutionDetails()
        details = replace(details, reasons=(*details.reasons, marker))
        self._entries[key] = (command_id, run_id, request.handler)
        self._entries.move_to_end(key)
        if len(self._entries) > self._capacity:
            self._entries.popitem(last=False)
        return replace(change, run=replace(change.run, details=details))

    def _reuse(self, request, previous, marker):
        from ..data import ArrayCatalog
        app = self._app
        source = previous.run
        for binding in source.outputs:
            app.permissions.require(request.selection.release, "read", binding.ref)
        _check_outputs(app, previous)
        values = []
        for binding in source.outputs:
            original = app.store.revisions.get(binding.ref)
            target = replace(binding.ref, revision_id=RevisionId(uuid4().hex))
            resolver = app.runtime.resolver
            if isinstance(resolver, ArrayCatalog) and binding.ref in resolver._sources:
                resolver.add(replace(resolver.source(binding.ref), ref=target))
            values.append((binding.role, ObjectRevision(target, original.snapshot, (binding.ref,))))
        details = ExecutionDetails(backend=REUSE_BACKEND, reasons=(marker, "source-run:" + source.run_id))
        outcome = ExecutionOutcome(tuple(values), source.parameters, details, value_maps=source.value_maps)
        return _finish_reusable(app, InvocationResult(request, outcome, ()))
