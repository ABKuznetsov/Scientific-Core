"""One direct preview. The selected storage representation never comes from method output."""
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json

from ..data import ArrayCatalog, ArrayRegion, SlicedInput
from ..provenance import IndexRegion
from ..project import ProjectConflict
from ..provenance import ExecutionDetails
from ..revisions import ExternalSnapshot
from ..transport.cache import CachePolicy
from ..transport.chunks import ChunkResolver
from ..transport.memory import _hold_payload
from .diagnostics import _phase


def _record(index, value, digest):
    desc = value.part.source
    return "array-region-v1:" + json.dumps({
        "input": index, "scope": "whole" if len(value.part.payload) == desc.content.size else "selected-blocks",
        "manifest_sha256": digest, "logical_sha256": desc.content.fingerprint.sha256,
        "shape": desc.shape, "dtype": desc.dtype, "item_size": desc.item_size, "order": desc.order,
        "byte_order": desc.byte_order, "region": [[s.start, s.stop, s.step] for s in value.region],
        "payload_sha256": sha256(value.part.payload).hexdigest(),
    }, sort_keys=True, separators=(",", ":"))


def prepare_slices(runtime, context, project_id, run_id, capability, inputs, parameters,
                   requested_parameters, validation):
    resolver = runtime.resolver
    regions = {i: item for i, item in enumerate(inputs) if type(item) is ArrayRegion}
    if not regions or not isinstance(resolver, (ChunkResolver, ArrayCatalog)):
        raise ValueError("A region preview requires an ArrayRegion and a chunk resolver.")
    bindings = tuple(item.binding if i in regions else item for i, item in enumerate(inputs))

    def owner(spec):
        if isinstance(resolver, ArrayCatalog):
            source = resolver.source(spec.binding.ref)
            if source.descriptor != spec.array.descriptor:
                raise ValueError("Region uses a different array layout.")
            return source.resolver
        return resolver

    def guard():
        context.checkpoint()
        runtime._require_open()
        if runtime.resolver is not resolver:
            raise ValueError("Storage changed during region execution.")
        if runtime.store.current(project_id).revision != request.expected:
            raise ProjectConflict("Stale project revision.")
        _, handler = runtime.plugins.bind(request.selection, bindings)
        if handler is not request.handler:
            raise ValueError("Handler changed during region execution.")

    with _phase("input"):
        request = runtime._capture(project_id, run_id, capability, bindings, parameters,
                                   requested_parameters, validation, None, regions=regions)
        guard()
        proofs = {}
        for i, spec in regions.items():
            snapshot = request.values[i][1].snapshot
            if type(snapshot) is not ExternalSnapshot or snapshot.content != spec.array.descriptor.content:
                raise ValueError("Region must name the exact external input.")
            proofs[i] = owner(spec)._binding(snapshot.content, spec.array)

    with ExitStack() as held:
        values = list(request.values)
        markers = []
        with _phase("slice"):
            for i, spec in regions.items():
                guard()
                part = spec.array.read(spec.region, policy=CachePolicy.BYPASS)
                held.enter_context(_hold_payload(spec.array._store._budget, len(part.payload)))
                value = SlicedInput(spec.binding.ref, spec.region, part)
                values[i] = (spec.binding.role, value)
                markers.append(_record(i, value, proofs[i]))
            guard()
        result = replace(request, values=tuple(values))._execute(context)
        guard()
        change = runtime.finish(result)
        with _phase("preview"):
            guard()
            for spec in regions.values():
                owner(spec)._binding(spec.array.descriptor.content, spec.array)
            for mapping in change.run.value_maps:
                if mapping.input in regions:
                    spec = regions[mapping.input]
                    if not mapping.source.within(IndexRegion.select(spec.array.descriptor.shape, spec.region)):
                        raise ValueError("Value mapping cites data outside the supplied slice.")
            details = change.run.details or ExecutionDetails()
            if any(reason.startswith("array-region-v1:") for reason in details.reasons):
                raise ValueError("Array region records are reserved for the runtime.")
            details = replace(details, reasons=(*details.reasons, *markers))
            return replace(change, run=replace(change.run, details=details))
