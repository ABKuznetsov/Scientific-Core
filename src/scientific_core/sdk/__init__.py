"""Version 1 local application interface."""

from contextlib import contextmanager
from inspect import signature
from uuid import uuid4

from .activation import ActivationManager
from .packages import PackageUpdates
from .compatibility import SDKIncompatible, compare_sdk, require_sdk, sdk_diagnostic, sdk_manifest
from .projects import ProjectSession

from ..transport import DataResolver, FileResolver
from ..lifecycle import ResourceScope, ScopeClosed
from ..commands import CommandSession
from ..commands.actions import ActionRegistry
from ..contracts import ContractRegistry
from ..contracts.families import FamilyRegistry
from ..permissions import AccessAudit, Permissions
from ..plugins.store import PackageStore
from ..plugins import PluginHost
from ..registry import Capability
from ..plugins import Selection
from ..project import ProjectConflict, ProjectStore
from ..revisions import ExternalSnapshot
from ..runtime import LocalRuntime
from ..runtime.diagnostics import _phase, _counters
from ..runtime.reuse import REUSE_BACKEND, _check_outputs
from ..schema import SchemaRegistry
from ..schema.migrations import MigrationRegistry
from ..schema.evolution import MigrationBlocked, MigrationPlan, MigrationPreview, MigrationStepError
from ..ui_model import CompositionRegistry, InteractionContext, Presentation

from ..plugins.package import SDK_API as API_VERSION


class Application:
    """Create a local SDK session with application-owned registries."""

    def __init__(self, store=None, *, package_directory=None, resolver: DataResolver | None = None,
                 storage_budget=None, audit_path=None, storage_timeout=None, history_host=None):
        """Create a local session around a supplied store or a new empty store. Registries are session-owned."""
        from ..platform_storage import _validate_timeout
        _validate_timeout(storage_timeout)
        self.storage_timeout = storage_timeout
        if storage_budget is not None:
            from ..resources import PersistentStorageBudget
            if type(storage_budget) is not PersistentStorageBudget:
                raise TypeError("Expected a persistent storage budget.")
        self.storage_budget = storage_budget
        self._default_host = None
        self._checkpoint_versions = {}
        self.audit = AccessAudit(audit_path)
        self.activation = ActivationManager(audit=self.audit)
        self.task_history = ()
        self._plans = {}
        self._plan_events = []
        self._workflow_sources = {}
        self._workflow_handlers = {}
        self.store = ProjectStore() if store is None else store
        self.schemas = SchemaRegistry()
        self.families = FamilyRegistry()
        self.contracts = ContractRegistry()
        self.permissions = Permissions(audit=self.audit)
        self.plugins = PluginHost(self.contracts, self.permissions)
        self.packages = None if package_directory is None else PackageStore(package_directory, self.plugins)
        self.runtime = LocalRuntime(self.store, self.contracts, self.plugins, self.schemas, resolver)
        self.commands = CommandSession(self.store, before_apply=self._check_acceptance,
                                       commit_guard=self._permission_guard)
        self.migrations = MigrationRegistry(self.runtime, commands=self.commands)
        self.actions = ActionRegistry(self.commands, self.schemas)
        self.presentation = Presentation()
        self.composition = CompositionRegistry(self.schemas, self.families, self.actions)
        self._page_origin = uuid4().hex
        self.lifecycle = ResourceScope()
        self.lifecycle.on_stop(self.activation.stop)
        self.lifecycle.on_stop(self.commands.close)
        self.lifecycle.on_stop(self.runtime.close)
        self.lifecycle.on_stop(self.permissions._stop)
        self.lifecycle.defer(self.migrations._close)
        self.lifecycle.defer(self._workflow_handlers.clear)
        self.lifecycle.own(self.activation, drain=True)
        self._history_memory = None
        if history_host is not None:
            try:
                self._bind_history(history_host)
                self._default_host = history_host
            except BaseException:
                self.close()
                raise

    def _bind_history(self, host):
        """One account per store, shared by every journal and view of this application."""
        from ..project.memory import HistoryMemory
        from ..resources import ResourceHost

        if type(host) is not ResourceHost:
            raise TypeError("Expected a ResourceHost for project history.")
        with self.lifecycle._guard():
            if self._history_memory is not None:
                return
            revisions = self.store.revisions
            if revisions._memory is not None:
                raise ValueError("This store already has a history owner.")
            account = HistoryMemory(host)
            with account.stage(revisions._revisions.values(), self.store.provenance._runs.values(),
                               parameters=revisions._parameters.values()):
                def release():
                    account.close()
                    revisions._memory = None
                    self._history_memory = None

                self.lifecycle.defer(release)
                self._history_memory = revisions._memory = account

    def resources(self, host=None, *, limits=None):
        """Create a resource group. Omit the host to share this session's automatic host."""
        return self._resources(self.lifecycle, host, limits)

    def _resources(self, scope, host, limits):
        from ..resources import ResourceGroup, ResourceHost
        from ..resources.budget import _validate
        if host is None:
            if self._default_host is None:
                candidate = ResourceHost.local(storage_budget=self.storage_budget)
                with self.lifecycle._guard():
                    if self._default_host is None:
                        self._default_host = candidate
            host = self._default_host
        if type(host) is not ResourceHost:
            raise TypeError("Expected a ResourceHost.")
        limits = host.limits if limits is None else limits
        _validate(limits, host.limits)
        with scope._guard():
            if (self.storage_budget is not None and host.storage_budget is not None
                    and self.storage_budget is not host.storage_budget):
                raise ValueError("Use the same persistent budget for the application and host.")
            return ResourceGroup(host, scope.child(), limits, storage_budget=self.storage_budget)

    def workflow_cache(self, project_id, *, resources, scope, policy, authorize, compatible=None,
                       directory=None, memory_bytes=0, disk_bytes=0, trust_history=False):
        """Enable exact results and optional versioned method state for one project and access scope."""
        from ..workflow.reuse import WorkflowCache
        return WorkflowCache(self, project_id, resources, scope, policy, authorize, compatible,
                             directory, memory_bytes, disk_bytes, trust_history)

    def adaptive_workflow(self, journal, project_id, workflow_id, *, rule, limits, resources, authorize,
                          steps=None, cache=None):
        """Create a durable local plan with steps, or rebind an existing one when steps is omitted."""
        from ..workflow.adaptive import AdaptiveWorkflow
        return AdaptiveWorkflow(self, journal, project_id, workflow_id, rule=rule, limits=limits,
                                resources=resources, authorize=authorize, steps=steps, cache=cache)

    def interaction(self, project_id, *, plan=None, context=None, policy="clear"):
        """Create a transient shared selection for this project and optional UI state context."""
        with self.lifecycle._guard():
            return InteractionContext(self, project_id, plan=plan, context=context, policy=policy)

    def graphics(self, dimensions, *, revision=None, current=None, history=32):
        """Own a transient 2D or 3D workspace and its last acknowledged presentation."""
        from ..graphics import GraphicsWorkspace
        with self.lifecycle._guard():
            return self.lifecycle.own(GraphicsWorkspace(dimensions, revision=revision, current=current,
                                                         history=history))

    def plot_workspace(self, series, viewport, **options):
        """Bind a 2D workspace to a host-owned series. See PlotWorkspace for options."""
        from ..plot import PlotWorkspace
        with self.lifecycle._guard():
            return self.lifecycle.own(PlotWorkspace(series, viewport, **options), drain=True)

    def virtual_array(self, sources, *, axis=0, axes=None, authorize, max_output_bytes=64 * 1024**2,
                      resource_group=None, block_cache_bytes=0, adaptive_cache=False):
        """Join exact external revisions, optionally permuting axes before window reads."""
        from ..data import VirtualArray
        with self.lifecycle._guard():
            return self.lifecycle.own(VirtualArray(self, sources, axis=axis, axes=axes, authorize=authorize,
                                                   max_output_bytes=max_output_bytes, resource_group=resource_group,
                                                   block_cache_bytes=block_cache_bytes,
                                                   adaptive_cache=adaptive_cache))

    def grid_array(self, refs, *, axis=0, axes=None, authorize, continuity=None, max_output_bytes=64 << 20):
        """Check exact grid components before returning a view in the requested axis order."""
        from ..data import GridArray, GridContinuity
        policy = GridContinuity() if continuity is None else continuity
        view = GridArray(self, tuple(refs), axis=axis, axes=axes, authorize=authorize,
                         continuity=policy, max_output_bytes=max_output_bytes)
        try:
            return self.lifecycle.own(view)
        except BaseException:
            view.close()
            raise

    def data_source(self, descriptor, provider=None, *, authorize, memory_budget=None, source_id=None):
        """Bind named queries to one provider and an explicit host policy."""
        from ..data import DataSource
        with self.lifecycle._guard():
            return self.lifecycle.own(DataSource(self.families, descriptor, provider, authorize, memory_budget,
                                                 source_id=source_id))

    def block_stream(self, project_id, stream_id, readers, *, max_blocks, max_bytes,
                     journal=None, memory_budget=None, disk_budget=None):
        """Create a session-owned bounded stream with optional durable commits."""
        from ..data import BlockStream
        with self.lifecycle._guard():
            return self.lifecycle.own(BlockStream(
                self, project_id, stream_id, readers, max_blocks=max_blocks, max_bytes=max_bytes,
                journal=journal, memory_budget=memory_budget, disk_budget=disk_budget))

    def collect_unused(self, checkpoints=(), *, keep=(), delete=False):
        """Plan or remove unused files in an exclusive FileResolver, retaining the entire live store."""
        from ..persistence import capture, collect_unused
        with self.lifecycle._guard():
            if not isinstance(self.runtime.resolver, FileResolver):
                raise TypeError("Expected a dedicated FileResolver.")
            return collect_unused(self.runtime.resolver, (capture(self.store), *checkpoints), keep=keep, delete=delete)

    def array_source(self, ref):
        """Resolve a declared array on an exact external revision of this session."""
        from ..data import ArrayCatalog
        with self.lifecycle._guard():
            catalog = self.runtime.resolver
            if not isinstance(catalog, ArrayCatalog):
                raise TypeError("Expected an array catalog.")
            source = catalog.source(ref)
            snapshot = self.store.revisions.get(ref).snapshot
            if not isinstance(snapshot, ExternalSnapshot) or snapshot.content != source.descriptor.content:
                raise ValueError("Array content does not match revision.")
            return source

    def compare_arrays(self, refs, *, authorize):
        """Report shape and scientific differences from the first revision without reading buffers."""
        from ..data.semantics import _differences
        refs = tuple(refs)
        if len(refs) < 2 or not callable(authorize):
            raise ValueError("Supply at least two revisions and an authorization check.")
        if any(authorize(ref) is not True for ref in refs):
            raise PermissionError("Array comparison denied.")
        first = self.array_source(refs[0])
        issues = []
        for i, ref in enumerate(refs[1:], 1):
            other = self.array_source(ref)
            issues.extend(_differences(first.semantics, other.semantics, i, shape=first.descriptor.shape,
                                       actual_shape=other.descriptor.shape, require_labels=True))
        if any(authorize(ref) is not True for ref in refs):
            raise PermissionError("Array comparison denied.")
        with self.lifecycle._guard():
            return tuple(issues)

    def trace_value(self, ref, selection=None, *, authorize, max_nodes=4096):
        """Follow one cell, a slice or a whole object to the recorded sources and runs."""
        from ..provenance.values import trace_value
        return trace_value(self, ref, selection, authorize, max_nodes)

    def close(self):
        """Stop the managed session, wait for workers and release owned resources once."""
        self.lifecycle.close()

    def __enter__(self):
        with self.lifecycle._guard():
            return self

    def __exit__(self, *exc):
        self.close()

    def plan_migration(self, project_id, targets, *, routes=None, selections=(), keep_unknown=False):
        """Inspect a project upgrade without invoking validators, methods or resolvers."""
        return self.migrations.plan(project_id, targets, routes=routes, selections=selections,
                                    keep_unknown=keep_unknown)

    def relation_issues(self, contract, inputs):
        """Return structured input relation diagnostics against this session's histories."""
        return self.contracts.relation_issues(contract, inputs, self.store.revisions,
                                              provenance=self.store.provenance)

    def _check_grants(self, change):
        run = change.run
        if run is not None and run.release is not None:
            if run.contract is None:
                raise ValueError("A release-bound command needs an exact contract.")
            capability = Capability(run.release.provider_id, run.method, run.contract)
            self.plugins.bind(Selection(capability, run.release), run.inputs)
            issues = self.relation_issues(run.contract, run.inputs)
            if issues:
                raise ValueError(tuple(map(str, issues)))
            if run.details is not None and run.details.backend == REUSE_BACKEND:
                for revision in change.revisions:
                    for parent in revision.parents:
                        self.permissions.require(run.release, "read", parent)
            _check_outputs(self, change)

    @contextmanager
    def _permission_guard(self, change):
        """Serialize release revocation with the final local or journal commit."""
        with self.permissions._lock:
            self.commands._require_open()
            with self.permissions._publication(lambda: self._check_grants(change)) as recheck:
                yield recheck

    def _check_acceptance(self, change, *, extra_refs=()):
        self._check_grants(change)
        if self.store.current(change.expected.project_id).revision != change.expected:
            raise ProjectConflict("Stale project revision.")
        run = change.run
        revisions = {rev.ref: rev for rev in change.revisions}
        refs = set(change.select)
        refs.update(extra_refs)
        if change.restore_from is not None:
            refs.update(self.store.get(change.restore_from).refs)
        if run is not None:
            refs.update(binding.ref for binding in run.inputs + run.outputs)
        for ref in refs.difference(revisions):
            revisions[ref] = self.store.revisions.get(ref)
        blobs = {rev.snapshot.content for rev in revisions.values() if isinstance(rev.snapshot, ExternalSnapshot)}
        resolver = self.runtime.resolver
        self.runtime._verify_content(revisions, blobs)
        if run is not None:
            from ..provenance import validate_layouts
            validate_layouts(run, revisions.__getitem__, resolver)
            if run.contract is not None and (run.contract.operation_id, run.contract.version) in self.contracts._contracts:
                from ..contracts import ContractData
                from ..data.semantics import _require
                from ..runtime import _ResultView
                complete = ContractData(run.inputs, run.outputs, run.parameters)
                view = _ResultView(self.store.revisions, change.revisions)
                _require(self.contracts.array_issues(run.contract, complete, view, resolver=resolver))
                self.contracts._require_valid(run.contract, complete, view,
                                              provenance=self.store.provenance, resolver=resolver)
        if blobs:
            if self.runtime.resolver is not resolver:
                raise ValueError("Storage changed during acceptance.")
            self._check_grants(change)

    def checkpoint(self, *, tasks=None, compact=False, deduplicate=False):
        """Return the entire checkpoint in memory. Managed calls reserve the result and work buffers."""
        from ..commands.checkpoint import save_session
        with _phase("checkpoint"):
            payload = save_session(self, self.task_history if tasks is None else tasks.history(),
                                   compact=compact, deduplicate=deduplicate)
            metrics = _counters()
            if metrics is not None:
                metrics.serialized_bytes += len(payload)
            return payload

    @staticmethod
    def probe_storage(directory):
        """Check storage on an existing local directory, without modifying a project."""
        from ..platform_storage import probe_storage
        return probe_storage(directory)

    @classmethod
    def create_project(cls, directory, project_id, *, namespace=None, required_sdk=None,
                       resolver=None, storage_budget=None, storage_timeout=None, configure_actions=None,
                       history_host=None):
        """Create a dedicated journal. Optional host setup receives (register, schemas)."""
        if required_sdk is not None:
            require_sdk(required_sdk)
        app = cls(ProjectStore(namespace=namespace), resolver=resolver, storage_budget=storage_budget,
                  storage_timeout=storage_timeout, history_host=history_host)
        try:
            app.store.create(project_id)
            if configure_actions is not None:
                configure_actions(app.actions.register, app.schemas)
            journal = app.create_journal(directory)
            journal._owns_app = True
            return ProjectSession(journal, project_id, _owner=True)
        except BaseException:
            app.close()
            raise

    @staticmethod
    def open_project(directory, project_id, *, bookmark=None, expected_position=None, read_only=False,
                     required_sdk=None, resolver=None, embedded=False, inline_limit=None,
                     storage_budget=None, storage_timeout=None, configure_actions=None, expected_catalog_id=None,
                     history_host=None, catalog_limit=None):
        """Verify project and bookmark before optional host setup (register, schemas)."""
        if required_sdk is not None:
            require_sdk(required_sdk)
        journal = Application.open_journal(directory, expected_position=expected_position, cleanup=False,
                                           expected_catalog_id=expected_catalog_id, history_host=history_host,
                                           catalog_limit=catalog_limit,
                                           resolver=resolver, embedded=embedded, inline_limit=inline_limit,
                                           storage_budget=storage_budget, storage_timeout=storage_timeout)
        try:
            project = ProjectSession(journal, project_id, bookmark=bookmark, read_only=read_only, _owner=True)
            if configure_actions is not None:
                configure_actions(journal.app.actions.register, journal.app.schemas)
            return project
        except BaseException:
            journal.close()
            raise

    def create_journal(self, directory, *, tasks=None):
        """Create a local SessionJournal for this application in an empty directory."""
        from ..persistence.journal import SessionJournal
        with self.lifecycle._guard():
            return SessionJournal.create(directory, self, tasks=tasks)

    @staticmethod
    def open_project_file(path, *, expected_id=None, memory_budget=None, catalog_limit=None):
        """Open a read-only portable index. Close the returned file after use."""
        from ..persistence.project_file import ProjectFile
        return ProjectFile(path, expected_id=expected_id, memory_budget=memory_budget, catalog_limit=catalog_limit)

    @staticmethod
    def restore_project_file(path, target, *, expected_id=None, backup=None, inline_limit=None,
                             storage_budget=None, storage_timeout=None, catalog_limit=None, resume=False):
        """Publish into a new directory. With resume, verify a previous publication by pinned ID."""
        from ..persistence.project_file import restore_project_file
        return restore_project_file(path, target, expected_id=expected_id, backup=backup,
                                    inline_limit=inline_limit, storage_budget=storage_budget,
                                    storage_timeout=storage_timeout,
                                    catalog_limit=catalog_limit, resume=resume)

    @staticmethod
    def open_journal(directory, *, streaming=True, inline_limit=None, embedded=False,
                     cleanup=True, expected_position=None, expected_catalog_id=None, catalog_limit=None, **options):
        """Restore a journal and, with embedded=True, its private backup of external content."""
        from ..persistence.journal import SessionJournal
        return SessionJournal.open(directory, streaming=streaming, inline_limit=inline_limit,
                                   embedded=embedded, cleanup=cleanup, expected_position=expected_position,
                                   expected_catalog_id=expected_catalog_id, catalog_limit=catalog_limit, **options)

    @staticmethod
    def inspect_journal(directory, *, embedded=False, resolver=None, inline_limit=None, storage_timeout=None,
                        catalog_limit=None):
        """Verify and replay the whole journal with no automatic cleanup."""
        from ..persistence.journal import inspect_journal
        return inspect_journal(directory, embedded=embedded, resolver=resolver, inline_limit=inline_limit,
                               storage_timeout=storage_timeout, catalog_limit=catalog_limit)

    @staticmethod
    def recover_journal(directory, target, *, expected_position, backup=None, embedded=False,
                        resolver=None, inline_limit=None, storage_budget=None, storage_timeout=None,
                        expected_catalog_id=None, catalog_limit=None):
        """Restore the requested position into a new, self-contained journal."""
        from ..persistence.journal import recover_journal
        return recover_journal(directory, target, expected_position=expected_position, backup=backup,
                               expected_catalog_id=expected_catalog_id, catalog_limit=catalog_limit,
                               embedded=embedded, resolver=resolver, inline_limit=inline_limit,
                               storage_budget=storage_budget, storage_timeout=storage_timeout)

    @classmethod
    def from_checkpoint(cls, payload, *, streaming=False, inline_limit=None, **options):
        """Restore bytes. Use streaming=True for bounded parsing of canonical Core bytes."""
        if type(streaming) is not bool or not streaming and inline_limit is not None:
            raise ValueError("An inline history limit requires streaming recovery.")
        if streaming:
            from io import BytesIO
            if type(payload) is not bytes:
                raise TypeError("Streaming checkpoint input requires immutable bytes.")
            return cls.open_checkpoint(BytesIO(payload), inline_limit=inline_limit, **options)
        from ..commands.checkpoint import open_session
        with _phase("restore"):
            return open_session(cls, payload, **options)

    def save_checkpoint(self, path, *, tasks=None, sync_directory=False, compact=False, deduplicate=False,
                        overwrite=False):
        """Create or replace a known checkpoint. Use overwrite=True only for intentional replacement."""
        from ..persistence.writing import save_file
        closed = self.lifecycle.closed
        history = self.task_history if tasks is None else tasks.history()
        save_file(self, path, history, compact, deduplicate, sync_directory, overwrite, closed=closed)

    @classmethod
    def open_checkpoint(cls, path, *, streaming=True, inline_limit=None, **options):
        """Read a checkpoint file and restore a new session using the supplied constructor options."""
        from hashlib import sha256
        from io import BytesIO
        from ..persistence.storage import _destination
        if type(streaming) is not bool or not streaming and inline_limit is not None:
            raise ValueError("An inline history limit requires streaming recovery.")
        if not isinstance(path, BytesIO):
            path = _destination(path)
        if streaming:
            from ..persistence.streaming import open_stream
            from ..persistence.state import _verify_external
            app, digest = open_stream(cls, path, inline_limit=inline_limit, **options)
            try:
                _verify_external(app)
            except BaseException:
                app.close()
                raise
        else:
            from ..persistence import read
            payload = read(path)
            digest = sha256(payload).hexdigest()
            app = cls.from_checkpoint(payload, **options)
        if not isinstance(path, BytesIO):
            app._checkpoint_versions[path] = digest
        return app

    @classmethod
    def upgrade_checkpoint(cls, source, target, *, project_id, bookmark=None, allow_legacy=False,
                           inline_limit=None, resolver=None, storage_budget=None, sync_directory=False,
                           storage_timeout=None):
        """Validate a session and subscription before creating a separate, current-format checkpoint.

        The owner supplies a new path and keeps the original for rollback. External
        payloads remain references. No new commands are accepted during this copy.
        """
        from ..persistence.storage import CheckpointConflict, _destination
        source, target = _destination(source), _destination(target)
        if source == target:
            raise CheckpointConflict(target, "exists", None)
        if type(allow_legacy) is not bool:
            raise TypeError("Expected a boolean legacy flag.")
        with cls.open_checkpoint(source, inline_limit=inline_limit, resolver=resolver,
                                 storage_budget=storage_budget, storage_timeout=storage_timeout) as app:
            current = app.store.current(project_id)
            sub = (app.commands.subscribe(project_id) if bookmark is None else
                   app.commands.resume(project_id, bookmark, allow_legacy=allow_legacy))
            receipt = {"project_id": project_id, "revision": current.revision.number,
                       "bookmark": sub.bookmark()}
            app.save_checkpoint(target, sync_directory=sync_directory)
            return receipt

    def catalog(self):
        """Describe registered resources and the SDK facade as JSON-compatible data."""
        from .project_action import ProjectActionTask
        from .project_preview import ProjectPreviewQueue
        from .publication import ProjectPublications
        from ..resources import (Resources, ResourceGroup, PreparedCache, WORKLOADS, ResourceHost, Telemetry,
                                 MachineBudget, SystemTelemetry, Continuation, AcousticBudget, AcousticStatus,
                                 MachineDecision, MachineUsage, MachineQueueUsage, SensorStatus, Temperature, Trend, ThermalForecast, cpu_widths,
                                 CpuTiming, CpuEstimate, CpuCalibration, calibrate_cpu,
                                 BatchTiming, BatchEstimate, BatchPlan, BlockReport, NativeUsage,
                                 ThermalPoint, ThermalProfile, ThermalResponse, SustainedLoad,
                                 LocalTelemetry, Policy, Implementation, plan, FramePacer, FrameTiming)
        from ..updates import (Artifact, Catalog, Health, Installer, SignedCatalog, UpdatePlanner,
                               UpdatePolicy, UpdateStore)
        from ..tasks import (TaskManager, TaskStream, TaskCompletion, DurableTaskStream,
                             StreamEntry, StreamRecovery, DurableCompletion, BatchProcessor)
        from ..events import EventCursor
        from ..ui_model import PlotFrame, PlotNavigation, SceneModel, SceneNavigation, SceneView
        from ..ui_model.workspace import Workspace
        from ..platform_storage import capabilities as storage_capabilities
        from ..runtime import WorkerLimits, ExecutionContext, ExternalRun
        from dataclasses import asdict
        from ..data import BufferPool, BufferSnapshot, DataCache, SharedColumn, DataSource, SQLiteProvider
        from ..data import (StreamingBuffer, StreamSnapshot, StreamChain, StreamStep, ChainResult,
                            StreamScheduler, StreamRecording)
        from ..data import (ArrayDescriptor, ArraySource, ArrayDraft, BlockProof, ChunkedArray,
                            NumericColumn, ScientificAxis, ScientificDataDescriptor, TimeSeries,
                            UniformAxis, VirtualArray, WindowDelta, WindowRequest, read_many)
        from ..transport.chunks import ChunkAssembly, ChunkStore, SealedDiskResolver
        from ..resources import PersistentStorageBudget
        from ..revisions import RevisionHistory
        from ..graphics import CurveBuffer, Geometry, Graphic, GraphicsWorkspace, ImageLayer, RenderPlan, Style, Transform
        from ..plot import PlotWorkspace, histogram
        from ..runtime.remote import DurableExecutor
        from ..persistence.journal import SessionJournal
        from ..persistence.project_file import ProjectFile
        from ..persistence.readers import ProjectReaders
        from ..data import ArrayCatalog, GridArray, GridContinuity, GridSpec, GridWindow
        from ..contracts import RELATION_KINDS, InputRelation, Port
        from ..provenance import IndexRegion, ValueMap
        from ..runtime import ExecutionOutcome
        from ..workflow.adaptive import AdaptiveWorkflow, PlanStep, PlanDecision, PlanLimits
        from ..workflow.quality import Control, OutputGoal, Strategy
        from ..workflow.reuse import ReusePolicy, WorkflowCache
        operations = (("Application", Application), ("checkpoint", Application.checkpoint),
                      ("from_checkpoint", Application.from_checkpoint), ("save_checkpoint", Application.save_checkpoint),
                      ("open_checkpoint", Application.open_checkpoint), ("catalog", Application.catalog),
                      ("upgrade_checkpoint", Application.upgrade_checkpoint),
                      ("interaction", Application.interaction), ("collect_unused", Application.collect_unused),
                      ("graphics", Application.graphics), ("plot_workspace", Application.plot_workspace),
                      ("block_stream", Application.block_stream),
                      ("data_source", Application.data_source),
                      ("virtual_array", Application.virtual_array),
                      ("grid_array", Application.grid_array),
                      ("resources", Application.resources),
                      ("plan_migration", Application.plan_migration),
                      ("relation_issues", Application.relation_issues),
                      ("adaptive_workflow", Application.adaptive_workflow),
                      ("workflow_cache", Application.workflow_cache),
                      ("create_project", Application.create_project),
                      ("open_project", Application.open_project),
                      ("create_journal", Application.create_journal),
                      ("open_journal", Application.open_journal),
                      ("inspect_journal", Application.inspect_journal),
                      ("recover_journal", Application.recover_journal),
                      ("probe_storage", Application.probe_storage),
                      ("close", Application.close))
        reference = [{"name": name, "signature": str(signature(operation)),
                      "description": operation.__doc__, "interface_version": API_VERSION}
                     for name, operation in operations]
        resource_api = (Application.resources, Resources, ResourceHost, ResourceHost.local, ResourceHost.usage,
                        ResourceHost.interaction, ResourceHost.queue_usage, ResourceGroup.memory_status, ResourceGroup.close,
                        ResourceGroup.buffer_pool, ResourceGroup.project_readers,
                        ResourceHost.sample, ResourceHost.recording_usage, MachineBudget, MachineBudget.default,
                        MachineBudget.set_acoustic_budget, AcousticBudget, AcousticStatus,
                        MachineBudget.history, MachineDecision, MachineUsage, SensorStatus, Temperature, Trend, ThermalForecast, cpu_widths,
                        CpuTiming, CpuTiming.from_report, CpuEstimate, CpuCalibration, calibrate_cpu,
                        BatchTiming, BatchEstimate, BatchPlan, ResourceGroup.plan_batch,
                        BlockReport, NativeUsage, ResourceGroup.run_blocks, ExternalRun, ExecutionContext.run_external,
                        MachineBudget.thermal_profiles, MachineBudget.reset_thermal_model,
                        ExecutionContext.recommended_slots, ExecutionContext.wait_for,
                        ThermalPoint, ThermalProfile, ThermalResponse, ThermalResponse.project, SustainedLoad,
                        MachineBudget.usage, MachineBudget.queue_usage, MachineQueueUsage, MachineBudget.refresh, MachineBudget.refresh_hint,
                        SystemTelemetry, ResourceGroup.child, Implementation, plan,
                        ResourceGroup.queue, ResourceGroup.adaptive_queue, Continuation,
                        ResourceGroup.task_stream, TaskStream.submit, TaskStream.poll, TaskStream.cancel,
                        TaskStream.submit_many, TaskStream.process_batch,
                        TaskStream.processor, DurableTaskStream.processor, BatchProcessor.poll, BatchProcessor.close,
                        TaskStream.seal, TaskStream.acknowledge, TaskStream.resources, TaskStream.close,
                        TaskCompletion,
                        ResourceGroup.create_task_stream, ResourceGroup.open_task_stream,
                        DurableTaskStream.submit, DurableTaskStream.seal, DurableTaskStream.cancel,
                        DurableTaskStream.submit_many, DurableTaskStream.process_batch,
                        DurableTaskStream.acknowledge_and_submit, DurableTaskStream.poll_adaptive,
                        DurableTaskStream.poll, DurableTaskStream.acknowledge, DurableTaskStream.inspect,
                        DurableTaskStream.interrupted, DurableTaskStream.reconcile, DurableTaskStream.retry,
                        DurableTaskStream.resources, DurableTaskStream.close, StreamEntry, DurableCompletion,
                        DurableTaskStream.recovery_status, StreamRecovery,
                        TaskManager.continuation, TaskManager.memory_warning,
                        ResourceGroup.run, ResourceGroup.drain_acquisition, ResourceGroup.reserve, ResourceGroup.prepared_cache,
                        PreparedCache.ready, PreparedCache.acquire, PreparedCache.usage, PreparedCache.close,
                        ResourceGroup.disk_resolver, ResourceGroup.data_cache,
                        ResourceGroup.streaming_buffer, StreamingBuffer.append, StreamingBuffer.acquire,
                        StreamingBuffer.window, StreamingBuffer.usage, StreamingBuffer.acknowledge,
                        StreamingBuffer.archive_next, StreamingBuffer.archive_pending,
                        StreamingBuffer.archive_working_bytes,
                        StreamingBuffer.scheduler, StreamScheduler.offer, StreamScheduler.request_plot,
                        StreamScheduler.request_compute, StreamScheduler.poll, StreamScheduler.retry,
                        StreamScheduler.cancel, StreamScheduler.usage, StreamScheduler.close,
                        ResourceGroup.recording, StreamRecording.offer, StreamRecording.disconnect,
                        StreamRecording.reconnect, StreamRecording.record_loss, StreamRecording.losses,
                        StreamRecording.read, StreamRecording.poll, StreamRecording.request_plot,
                        StreamRecording.request_compute, StreamRecording.cancel, StreamRecording.retry,
                        StreamRecording.confirm_archive, StreamRecording.usage, StreamRecording.close,
                        StreamRecording.checkpoint, StreamRecording.storage, StreamRecording.queue_status,
                        StreamRecording.wait_writable,
                        StreamRecording.compression_status, StreamRecording.pause_compression,
                        StreamRecording.resume_compression,
                        StreamRecording.discard_compression_progress,
                        StreamingBuffer.close, StreamSnapshot.sample, StreamSnapshot.batch,
                        StreamSnapshot.refinement_bytes,
                        StreamingBuffer.chain, StreamStep, StreamChain.run, StreamChain.working_bytes,
                        StreamChain.usage, StreamChain.close, ChainResult.interval,
                        DataCache.bind, DataCache.usage, DataCache.resize, DataCache.close,
                        SharedColumn.acquire, SharedColumn.derive, SharedColumn.reduce_many,
                        SharedColumn.working_bytes, SharedColumn.prefetch,
                        ResourceGroup.preview, TaskManager.submit, TaskManager.resource_report,
                        TaskManager.poll, TaskManager.get, TaskManager.resources, TaskManager.cancel,
                        TaskManager.close, TaskManager.retained_ids,
                        TaskManager.take_result, TaskManager.discard_result, Telemetry, Policy,
                        LocalTelemetry, LocalTelemetry.record_frame, ResourceGroup.frame_budget_ms,
                        FrameTiming, FramePacer, ResourceGroup.frame_pacer, FramePacer.request,
                        FramePacer.set_display, FramePacer.callback, FramePacer.rendered, FramePacer.rates,
                        FramePacer.begin, FramePacer.complete, FramePacer.set_visible, FramePacer.idle,
                        FramePacer.close,
                        BufferPool, BufferPool.writer, BufferPool.close, BufferSnapshot.readinto)
        resource_info = {"version": 1, "experimental": True, "scope": "trusted-local",
                         "memory": ["used", "retained_bytes", "cached_bytes"], "workloads": list(WORKLOADS),
                         "operations": {op.__qualname__: str(signature(op)) for op in resource_api}}
        def navigation_info(controller, *types):
            operations = {op.__name__: str(signature(op)) for op in (controller, *types)}
            if controller is SceneNavigation:
                operations["SceneModel.from_buffers"] = str(signature(SceneModel.from_buffers))
            if controller is PlotNavigation:
                operations["PlotFrame.repaint"] = str(signature(PlotFrame.repaint))
            for name in ("request", "poll", "report_render", "settle", "cancel", "close"):
                operations[f"{controller.__name__}.{name}"] = str(signature(getattr(controller, name)))
            return {"version": 1, "experimental": True, "scope": "trusted-local",
                    "operations": operations}

        recovery_api = {SQLiteProvider: ("prepare_receipts",), DataSource: ("receipt", "write_once"),
                        ResourceGroup: ("create_task_stream", "open_task_stream", "recover_project_file"),
                        DurableTaskStream: ("inspect", "recovery_status", "interrupted", "retry", "reconcile", "acknowledge",
                                            "acknowledge_and_submit", "poll_adaptive",
                                            "submit_many", "process_batch", "processor"),
                        DurableExecutor: ("submit", "run", "retry", "local_attempts", "reconcile",
                                          "reconnect", "inspect_local"),
                        Application: ("probe_storage", "open_journal", "inspect_journal", "recover_journal",
                                      "restore_project_file"),
                        ResourceScope: ("status", "close"),
                        ProjectSession: ("publish_result", "command_receipt", "command_run"),
                        SessionJournal: ("output_receipt", "accept_output", "accept_migration", "verify", "backup", "compact",
                                         "compact_if_smaller", "collect_unused_blocks", "resume_block_collection", "close")}
        recovery_info = {"version": 1, "experimental": True,
                         "operations": {f"{owner.__name__}.{name}": str(signature(getattr(owner, name)))
                                        for owner, names in recovery_api.items() for name in names}}
        adaptive = (InputRelation, PlanStep, PlanDecision, PlanLimits, ReusePolicy,
                    OutputGoal, Control, Strategy, Strategy.cost_ms, AdaptiveWorkflow.refine,
                    WorkflowCache.usage, WorkflowCache.clear, AdaptiveWorkflow.run,
                    AdaptiveWorkflow.request_decision, AdaptiveWorkflow.decide,
                    AdaptiveWorkflow.retry, AdaptiveWorkflow.discard, AdaptiveWorkflow.cancel)
        adaptive_info = {"version": 1, "experimental": True,
                         "relations": list(RELATION_KINDS), "scope": "trusted-local",
                         "operations": {op.__qualname__: str(signature(op)) for op in adaptive}}
        updates = (Artifact, Catalog, Catalog.decode, SignedCatalog, UpdatePolicy, UpdatePlanner.plan,
                   Health, Installer, UpdateStore, UpdateStore.discover, UpdateStore.plan, UpdateStore.stage,
                   UpdateStore.activate, UpdateStore.status, UpdateStore.receipts, UpdateStore.recover, UpdateStore.open,
                   UpdateStore.current, UpdateStore.path, UpdateStore.forget_previous, UpdateStore.remove)
        update_info = {"version": 1, "experimental": True, "scope": "trusted-local",
                       "operations": {("UpdateStore." + op.__name__ if op.__qualname__.startswith("Activation.")
                                       else op.__qualname__): str(signature(op)) for op in updates}}
        def local_api(*calls):
            return {"version": 1, "experimental": True, "scope": "trusted-local",
                    "operations": {op.__qualname__: str(signature(op)) for op in calls}}
        evolution = local_api(Application.plan_migration, SchemaRegistry.versions, SchemaRegistry.availability,
                              ContractRegistry.compare, ContractRegistry.missing_rules, ContractRegistry.register_extension,
                              FamilyRegistry.discover, PluginHost.discover, PluginHost.candidates,
                              MigrationPlan.describe, SessionJournal.accept_migration)
        for name in ("plan", "prepare_plan", "accept", "discard"):
            evolution["operations"]["MigrationRegistry." + name] = str(signature(getattr(MigrationRegistry, name)))
        evolution["policy"] = {"path": "unique_shortest", "provider": "exact",
                               "publication": "explicit_in_memory", "journal_publication": "durable_migration_once",
                               "unknown_schema": "block"}
        return {"api_version": API_VERSION, "sdk_facade": reference, "sdk_contract": sdk_manifest(),
                "resources": resource_info,
                "component_lifecycle": local_api(Permissions.grant, Permissions.require, Permissions.revoke,
                                        Permissions.revoke_release, ActivationManager.register, ActivationManager.allow,
                                        ActivationManager.components, ActivationManager.activate_group,
                                        ActivationManager.suspend_group, ActivationManager.grant, ActivationManager.client,
                                        ActivationManager.revoke, ActivationManager.revoke_actor, AccessAudit.events,
                                        ProjectPublications, ProjectPublications.propose, ProjectPublications.discard,
                                        PackageUpdates, PackageUpdates.activate, PackageUpdates.recover, PackageUpdates.open),
                "evolution": evolution,
                "block_assembly": local_api(ChunkStore.assembly, ChunkAssembly.publish),
                "array_grids": local_api(GridSpec, GridContinuity, Application.grid_array, GridArray.validate,
                                         GridArray.read, GridArray.sample_region, GridArray.source_cell,
                                         GridArray.close, GridWindow.cell, ProjectFile.grid),
                "array_science": local_api(ScientificAxis, ScientificDataDescriptor, Application.compare_arrays,
                                           Port, ContractRegistry.array_issues, IndexRegion, IndexRegion.select,
                                           ValueMap, ExecutionOutcome, Application.trace_value, VirtualArray.source_cell),
                "project_files": local_api(SessionJournal.save_project_file, Application.open_project_file,
                                           Application.restore_project_file, ResourceGroup.recover_project_file,
                                           ProjectFile.info, ProjectFile.arrays,
                                           ResourceGroup.project_readers, ProjectReaders.open, ProjectReaders.stats,
                                           ProjectReaders.close, ProjectReaders.trim_history,
                                           ProjectFile.index_history, ProjectFile.index_history_async,
                                           ProjectFile.history_window, ProjectFile.verify_array,
                                           ProjectFile.read_array, ProjectFile.verify, ProjectFile.close,
                                           Application.array_source, ArrayCatalog, ArrayCatalog.add, ArrayCatalog.source,
                                           SessionJournal.array_store, SessionJournal.stage_array,
                                           SessionJournal.collect_unused_blocks, SessionJournal.resume_block_collection),
                "projects": local_api(Application.create_project, Application.open_project, SessionJournal.project,
                                      ProjectSession.status, ProjectSession.object_id, ProjectSession.current,
                                      ProjectSession.action_catalog, ProjectSession.invoke, ProjectSession.subscribe,
                                      ProjectSession.start_action, Workspace.invoke, Workspace.start_action,
                                      ProjectActionTask.poll, ProjectActionTask.cancel,
                                      ProjectActionTask.commit, ProjectActionTask.close,
                                      ProjectSession.read, ProjectSession.compare, ProjectSession.history,
                                      ProjectSession.command_receipt, ProjectSession.command_run,
                                      ProjectSession.publish_result, ProjectSession.retry_preview,
                                      ProjectSession.scan_preview_recovery, ProjectSession.recover_pending_previews,
                                      ProjectSession.upgrade_preview_recovery,
                                      ProjectSession.preview_change, ProjectSession.preview_queue,
                                      ProjectPreviewQueue.request, ProjectPreviewQueue.poll,
                                      ProjectPreviewQueue.accept, ProjectPreviewQueue.reject,
                                      ProjectPreviewQueue.save_acceptance,
                                      ProjectPreviewQueue.review_recovery,
                                      ProjectPreviewQueue.cancel, ProjectPreviewQueue.close,
                                      ProjectSession.bookmark, ProjectSession.apply, ProjectSession.undo,
                                      ProjectSession.redo, ProjectSession.restore, ProjectSession.close, require_sdk),
                "history": local_api(RevisionHistory.usage, RevisionHistory.set_inline_limit,
                                     CommandSession.history, SessionJournal.undo, SessionJournal.redo,
                                     ProjectStore.compare, CommandSession.event_cursor, CommandSession.events,
                                     CommandSession.subscribe, EventCursor.encode, EventCursor.decode,
                                     SessionJournal.apply, SessionJournal.accept_migration,
                                     PersistentStorageBudget, PersistentStorageBudget.usage, SessionJournal.compact,
                                     SessionJournal.compact_with_preview_recovery),
                "virtual_windows": local_api(Application.virtual_array, ArrayDescriptor, ArraySource,
                                             ScientificAxis, ScientificDataDescriptor,
                                             VirtualArray.plan, VirtualArray.read, VirtualArray.sample_region,
                                             VirtualArray.prepare_window, WindowRequest.read,
                                             VirtualArray.begin_edit, ChunkedArray.begin_edit, ChunkedArray.patched,
                                             ArrayDraft.plan, ArrayDraft.read, ArrayDraft.plan_patch, ArrayDraft.patched,
                                             ArrayDraft.proof, BlockProof.verify, ArrayDraft.plan_finalize,
                                             ArrayDraft.finalize, VirtualArray.read_delta,
                                             VirtualArray.block_usage, WindowDelta.apply,
                                             VirtualArray.prefetch, SealedDiskResolver.mapping_usage,
                                             SealedDiskResolver.trim_mappings, SealedDiskResolver.share,
                                             NumericColumn.from_array, NumericColumn.mapped, TimeSeries, UniformAxis, TimeSeries.save_extrema,
                                             TimeSeries.load_extrema, TimeSeries.prepare_extrema,
                                             ChunkedArray.read_many, read_many),
                "graphics": local_api(GraphicsWorkspace, Graphic, Geometry, Style, ImageLayer, Transform,
                                      Transform.identity, Transform.translate, Transform.rotate, Transform.scale,
                                      GraphicsWorkspace.put, GraphicsWorkspace.get, GraphicsWorkspace.remove,
                                      GraphicsWorkspace.layer, GraphicsWorkspace.select, GraphicsWorkspace.vertex,
                                      GraphicsWorkspace.nearest, GraphicsWorkspace.transform, GraphicsWorkspace.undo,
                                      GraphicsWorkspace.begin_preview, GraphicsWorkspace.finish_preview,
                                      GraphicsWorkspace.redo, GraphicsWorkspace.plan, GraphicsWorkspace.render,
                                      GraphicsWorkspace.invalidate, GraphicsWorkspace.drawing_svg, RenderPlan.write_curve,
                                      RenderPlan.curve_buffer, CurveBuffer.write_changes, CurveBuffer.write_into,
                                      PlotWorkspace, PlotWorkspace.curve, PlotWorkspace.navigation,
                                      PlotWorkspace.preview_transform,
                                      PlotWorkspace.pan, PlotWorkspace.zoom, PlotWorkspace.reset, PlotWorkspace.autoscale,
                                      PlotWorkspace.set_view, PlotWorkspace.pick, PlotWorkspace.measure,
                                      PlotWorkspace.frame, PlotWorkspace.plan, PlotWorkspace.svg, histogram),
                "plot_navigation": navigation_info(PlotNavigation),
                "scene_navigation": navigation_info(SceneNavigation, SceneView),
                "updates": update_info,
                "platform_storage": asdict(storage_capabilities()),
                "worker_limits": WorkerLimits.capabilities(),
                "adaptive": adaptive_info,
                "recovery": recovery_info,
                "schemas": self.schemas.catalog(),
                "actions": self.actions.catalog(), "contracts": self.contracts.catalog(), "capabilities": self.plugins.catalog(),
                "extension_families": self.families.catalog(),
                "placements": self.presentation.placements(), "migrations": self.migrations.catalog(),
                "execution": {"adapters": ["direct", "process"], "package_adapters": ["direct", "process"],
                              "trust": "trusted-local"},
                "components": self.presentation.catalog(), "composition": self.composition.catalog()}
