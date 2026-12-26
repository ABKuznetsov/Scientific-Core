"""Versioned contracts for applications using the local project SDK."""


class SDKIncompatible(ValueError):
    """The installed SDK cannot satisfy a client's declared requirements."""

    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__("The required SDK contract is incompatible with this installation.")


def require_sdk(required):
    """Check a saved SDK profile before opening any project files."""
    report = compare_sdk(required)
    if not report["compatible"]:
        raise SDKIncompatible(report["issues"])


def sdk_diagnostic(error):
    """Classify a failure without including stored data, file names or exception text."""
    import errno
    from concurrent.futures import CancelledError
    from ..events import BookmarkError, CursorConflict
    from ..persistence.journal import JournalCommitUnknown, JournalInvalid, JournalPositionConflict, PendingProjectEdits
    from ..platform_storage import StorageBusy
    from ..resources import AdmissionTimeout, MachineError, ResourceBusy
    from ..runtime import ExternalProcessError, NativeThreadLimit
    from ..resources.storage import StorageQuotaExceeded
    from ..persistence import CheckpointConflict, DirectorySyncError
    from ..project import ProjectConflict
    from ..lifecycle import ScopeClosed
    from ..data import ArrayMismatch, RecordingCorrupt, RecordingIOError, StreamConflict, StreamGap
    from ..workflow.plan import PlanLimitExceeded

    if isinstance(error, PlanLimitExceeded):
        code = "workflow.limit"
    elif isinstance(error, NativeThreadLimit):
        code = "resource.native_threads"
    elif isinstance(error, ExternalProcessError):
        code = "execution.external_exit"
    elif isinstance(error, AdmissionTimeout):
        code = "resource.admission_timeout"
    elif isinstance(error, MachineError):
        code = error.code
    elif isinstance(error, ResourceBusy) and error.resource in (
            "outstanding", "frame_buffers", "ingress", "archive_backlog", "compression_backlog",
            "recording_writer", "recording_io", "source_buffer"):
        code = "resource.backpressure"
    elif isinstance(error, ResourceBusy):
        code = "resource.busy"
    elif isinstance(error, RecordingIOError):
        code = {"reopen_required": "recording.commit_unknown", "disk_full": "storage.full",
                "busy": "storage.busy", "disconnected": "recording.disconnected"}.get(error.code, "io.error")
    elif isinstance(error, RecordingCorrupt):
        code = "recording.corrupt"
    elif isinstance(error, StreamConflict):
        code = "stream.conflict"
    elif isinstance(error, StreamGap):
        code = "stream.gap"
    elif isinstance(error, DirectorySyncError):
        code = "checkpoint.durability_unknown"
    elif isinstance(error, JournalCommitUnknown):
        code = "journal.commit_unknown"
    elif isinstance(error, OSError) and error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)):
        code = "storage.full"
    elif isinstance(error, OSError) and error.errno == errno.EROFS:
        code = "storage.read_only"
    elif isinstance(error, OSError) and error.errno in (errno.EIO, errno.ENODEV, errno.ENXIO):
        code = "storage.device"
    elif isinstance(error, BookmarkError) and error.reason in ("legacy", "filter", "invalid"):
        code = "bookmark." + error.reason
    elif isinstance(error, CheckpointConflict) and error.reason in ("changed", "exists", "missing", "not_regular"):
        code = "checkpoint." + error.reason
    else:
        kinds = ((SDKIncompatible, "sdk.incompatible"),
                 (StorageBusy, "storage.busy"), (StorageQuotaExceeded, "storage.quota"),
                 (JournalInvalid, "journal.invalid"), (JournalPositionConflict, "journal.position"),
                 (FileExistsError, "storage.exists"), (FileNotFoundError, "storage.missing"),
                 (CursorConflict, "bookmark.history"), (CancelledError, "operation.cancelled"),
                 (PendingProjectEdits, "project.pending_edits"),
                 (ProjectConflict, "project.conflict"), (ScopeClosed, "session.closed"),
                 (ArrayMismatch, "array.incompatible"), (MemoryError, "resource.memory"),
                 (IndexError, "argument.invalid"), (KeyError, "lookup.missing"), (PermissionError, "access.denied"),
                 (OSError, "io.error"), (TypeError, "argument.type"),
                 (ValueError, "argument.invalid"))
        code = next((name for kind, name in kinds if isinstance(error, kind)), "unknown")
    return {"code": code, "action": _ACTIONS.get(code, "inspect")}


_ACTIONS = {
    "resource.native_threads": "check_worker_parallelism", "execution.external_exit": "inspect_worker",
    "array.incompatible": "check_array_declarations", "resource.memory": "reduce_working_set",
    "resource.admission_timeout": "retain_input", "resource.backpressure": "retain_input",
    "resource.busy": "retry_later",
    "resource.machine": "inspect_budget",
    "resource.machine_profile": "align_machine_policy",
    "recording.commit_unknown": "reopen_and_verify", "recording.disconnected": "reconnect_source",
    "recording.corrupt": "verify_backup", "stream.conflict": "verify_input",
    "stream.gap": "reconcile_source",
    "project.pending_edits": "resolve_session_edits",
    "sdk.incompatible": "review_sdk_contract",
    "operation.cancelled": "review_before_retry",
    "workflow.limit": "review_plan_limits",
    "storage.busy": "retry_later", "storage.full": "free_storage",
    "storage.read_only": "check_volume", "storage.quota": "check_budget",
    "journal.commit_unknown": "reopen_and_verify",
    "journal.invalid": "verify_backup", "journal.position": "reconcile_history",
    "storage.exists": "choose_new_path", "storage.missing": "locate_source",
    "storage.device": "check_volume",
    "access.denied": "check_access",
    "bookmark.legacy": "verify_source", "bookmark.filter": "check_project",
    "bookmark.invalid": "check_bookmark", "bookmark.history": "reconcile_history",
    "checkpoint.changed": "reopen_or_save_copy", "checkpoint.exists": "choose_new_path",
    "checkpoint.missing": "inspect_storage", "checkpoint.not_regular": "choose_new_path",
    "checkpoint.durability_unknown": "verify_replacement", "project.conflict": "reload_revision",
    "session.closed": "reopen", "lookup.missing": "check_identifier", "io.error": "inspect_storage",
    "argument.type": "check_input", "argument.invalid": "check_input", "unknown": "inspect",
}


def _parameters(operation):
    from inspect import Parameter, signature
    result = []
    for p in signature(operation).parameters.values():
        if p.name == "self":
            continue
        row = {"name": p.name, "kind": p.kind.name}
        if p.default is not Parameter.empty:
            # This profile has only literal defaults. Keep None distinct from
            # no default, and False distinct from the integer zero.
            row["default"] = repr(p.default)
        result.append(row)
    return result


def sdk_manifest():
    """Describe the versioned local project profile, independently of live registrations."""
    from . import Application, API_VERSION, ProjectSession
    from .project_action import ProjectActionTask
    from .project_preview import ProjectPreviewQueue
    from ..commands import CommandSession
    from ..commands.actions import Action, ActionRegistry
    from ..data import (ArrayDescriptor, ArraySource, ArrayDraft, BlockProof, ChunkedArray,
                        ScientificAxis, ScientificDataDescriptor, VirtualArray, WindowRequest)
    from ..schema import SchemaDescriptor, SchemaRegistry
    from ..ui_model.workspace import Workspace
    from ..persistence.journal import SessionJournal
    from ..persistence.project_file import ProjectFile
    from ..persistence.readers import ProjectReaders
    from ..resources import MachineBudget, ResourceGroup, ResourceHost, Resources, Reservation, PreparedKey, PreparedCache
    from ..tasks import TaskManager
    from ..data import BufferPool, BufferSnapshot, DataCache, SharedColumn, StreamRecording
    from ..transport.chunks import ChunkAssembly, ChunkStore
    from ..data import ArrayCatalog, GridArray, GridContinuity, GridSpec, GridWindow
    from ..contracts import ContractRegistry, Port
    from ..provenance import IndexRegion, ValueMap
    from ..runtime import ExecutionContext, ExecutionOutcome, LocalRuntime, ProcessAdapter, WorkerLimits
    from ..runtime.batch import BatchItem, prepare_batch
    from ..ui_model import SceneNavigation
    from ..runtime.reuse import ReusableMethod
    from ..workflow.adaptive import AdaptiveWorkflow
    from ..workflow.incremental import Calculation, IncrementalWorkflow, SelectedInput
    from ..workflow.plan import PlanDecision, PlanLimits, PlanStep
    from ..workflow.quality import Control, OutputGoal, Strategy
    from ..workflow.reuse import ReusePolicy, WorkflowCache
    from ..workflow.scientific import FromOutput
    from ..lifecycle import ResourceScope
    from ..events import EventSubscription, EventCursor
    from ..project import ProjectChange, ProjectStore
    from .. import ObjectRevision, ProjectRevision, Snapshot, RevisionId, RevisionRef, SchemaRef
    from ..developer_kit import build_contract, compose, operation_template, validate_contract

    operations = {}

    def add(call, result, owner="host", publication="none", errors=(), *, module=None, access="local"):
        name = (module or call.__module__) + "." + call.__qualname__
        operations[name] = {"parameters": _parameters(call), "result": result,
                            "owner": owner, "access": access, "publication": publication,
                            "errors": list(errors)}

    read = ("io.error", "argument.invalid", "access.denied")
    write = ("checkpoint.changed", "checkpoint.missing", "checkpoint.exists",
             "checkpoint.not_regular", "checkpoint.durability_unknown", "io.error", "access.denied")
    resume = ("bookmark.legacy", "bookmark.invalid", "bookmark.filter",
              "bookmark.history", "session.closed")
    add(Application, "Application")
    add(Application.open_checkpoint, "Application", errors=read, access="read")
    add(Application.save_checkpoint, "None", publication="compare_or_create_unless_overwrite",
        errors=write, access="write")
    add(Application.upgrade_checkpoint, "UpgradeReceipt.v1", publication="create_copy",
        errors=(*resume, *write, "argument.invalid", "lookup.missing"), access="read_and_create")
    add(Application.catalog, "dict")
    add(Application.close, "None", publication="close_session")
    inspection = ("storage.busy", "storage.device", "storage.missing", "journal.invalid",
                  "access.denied", "io.error")
    publication = (*inspection, "storage.full", "storage.read_only", "storage.quota",
                   "journal.commit_unknown", "storage.exists", "session.closed", "project.conflict")
    add(Application.probe_storage, "StorageProbe.v1", access="temporary_write", errors=read)
    add(Application.create_journal, "SessionJournal", "session", "create_journal", publication,
        access="write")
    add(Application.open_journal, "SessionJournal", "host", "optional_cleanup",
        (*inspection, "journal.position"), access="read_and_lock")
    add(Application.inspect_journal, "JournalInspection.v1", errors=inspection, access="read_and_lock")
    add(Application.recover_journal, "JournalRecovery.v1", publication="new_directory",
        errors=(*publication, "journal.position"), access="read_and_create")
    add(SessionJournal.verify, "JournalVerification", "session", "optional_cleanup",
        (*inspection, "session.closed", "project.conflict"), access="read_and_lock")
    add(SessionJournal.backup, "JournalVerification", "session", "new_directory", publication, access="write")
    add(SessionJournal.apply, "ProjectState", "session", "durable_command_once", publication, access="write")
    navigation = (*publication, "argument.type", "argument.invalid", "lookup.missing")
    for call in (SessionJournal.undo, SessionJournal.redo):
        add(call, "ProjectState", "session", "durable_navigation_once", navigation, access="write")
    project_read = (*resume, "project.conflict", "project.pending_edits", "lookup.missing",
                    "argument.type", "argument.invalid")
    add(Application.create_project, "ProjectSession", "host", "create_journal",
        (*navigation, "sdk.incompatible"), access="write")
    add(Application.open_project, "ProjectSession", "host", "own_journal",
        (*inspection, *project_read, "journal.position", "sdk.incompatible"), access="read_and_lock")
    add(SessionJournal.project, "ProjectSession", "session", "borrow_journal", project_read)
    add(SessionJournal.storage_stats, "JournalStorage.v1", "session", errors=project_read)
    add(ProjectSession.history_window, "HistoryWindow.v1", "session", errors=project_read)
    add(ProjectSession.status, "ProjectStatus.v1", "session")
    add(ProjectSession.close, "None", "session", "close_view_and_owned_journal")
    add(ProjectSession.current, "ProjectState", "session", errors=project_read)
    add(ProjectSession.read, "ObjectRevision", "session", errors=project_read)
    add(ProjectSession.object_id, "ObjectId", "session", errors=project_read)
    add(ProjectSession.compare, "ProjectDiff", "session", errors=project_read)
    add(ProjectSession.preview_change, "ProjectDiff", "session",
        errors=tuple(dict.fromkeys((*project_read, *inspection, "operation.cancelled"))),
        access="read_and_lock")
    add(ProjectSession.preview_queue, "ProjectPreviewQueue", "session", "own_worker_queue",
        ("session.closed", "project.conflict", "project.pending_edits", "argument.type", "argument.invalid"))
    add(ProjectPreviewQueue.request, "int", "subscriber", "replace_pending_preview",
        ("session.closed", "project.conflict", "project.pending_edits", "argument.type", "argument.invalid"))
    add(ProjectPreviewQueue.poll, "PreviewResult[ProjectPreview] | None", "subscriber",
        "consume_preview", tuple(dict.fromkeys((*project_read, *inspection, "operation.cancelled"))),
        access="read_and_lock")
    add(ProjectPreviewQueue.accept, "ProjectState", "session", "durable_project_command_once",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="write")
    add(ProjectPreviewQueue.save_acceptance, "None", "session", "save_preview_recovery_file",
        (*navigation, "project.pending_edits", "operation.cancelled", "checkpoint.exists",
         "checkpoint.not_regular", "checkpoint.durability_unknown"), access="write")
    add(ProjectPreviewQueue.review_recovery, "ProjectPreview", "subscriber", "replace_pending_preview",
        tuple(dict.fromkeys((*project_read, *inspection, "journal.position", "operation.cancelled"))),
        access="read_and_lock")
    add(ProjectPreviewQueue.reject, "None", "subscriber", "discard_preview",
        ("session.closed", "project.conflict"))
    add(ProjectPreviewQueue.cancel, "None", "subscriber", "cancel_preview", ("session.closed",))
    add(ProjectPreviewQueue.close, "None", "subscriber", "close_preview_queue")
    add(ProjectSession.bookmark, "Bookmark.v1", "subscriber", errors=project_read)
    add(ProjectSession.history, "HistoryPage.v1", "subscriber", "advance_cursor", project_read)
    for lookup, result in ((ProjectSession.command_receipt, "JournalReceipt | None"),
                           (ProjectSession.command_run, "ProvenanceRecord | None")):
        add(lookup, result, "session",
            errors=("session.closed", "project.conflict", "project.pending_edits", "argument.invalid",
                    "storage.busy", "storage.missing", "storage.device", "access.denied", "io.error"),
            access="read_and_lock")
    add(ProjectSession.retry_preview, "ProjectState", "session", "durable_project_command_once",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="write")
    add(ProjectSession.scan_preview_recovery, "tuple[PreviewRecoveryEntry]", "session",
        errors=tuple(dict.fromkeys((*project_read, *inspection, "operation.cancelled"))),
        access="read_and_lock")
    add(ProjectSession.recover_pending_previews, "tuple[PreviewRecoveryEntry]", "session",
        "durable_project_command_once",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="write")
    add(ProjectSession.upgrade_preview_recovery, "bool", "session", "upgrade_preview_recovery_file",
        (*navigation, "project.pending_edits", "journal.position", "checkpoint.durability_unknown",
         "operation.cancelled"), access="write")
    add(ProjectSession.action_catalog, "ActionCatalog.v1", "session", errors=project_read,
        access="host_actions")
    add(ProjectSession.subscribe, "EventSubscription", "subscriber", errors=project_read)
    add(ProjectSession.invoke, "ProjectState", "session", "durable_action_once",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="write")
    add(Workspace.invoke, "ProjectState", "session", "action_via_owner",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="host_actions")
    add(ProjectSession.start_action, "ProjectActionTask", "session", "prepare_action",
        (*project_read, *inspection, "operation.cancelled"), access="host_actions")
    add(Workspace.start_action, "ProjectActionTask", "session", "prepare_action",
        (*project_read, *inspection, "operation.cancelled"), access="host_actions")
    add(ProjectActionTask.poll, "ActionProgress", "subscriber", "collect_action", ("session.closed",))
    add(ProjectActionTask.cancel, "None", "subscriber", "cancel_action", ("session.closed",))
    add(ProjectActionTask.commit, "ProjectState", "session", "durable_action_once",
        (*navigation, "project.pending_edits", "operation.cancelled"), access="write")
    add(ProjectActionTask.close, "None", "subscriber", "close_action")
    array_args = ("argument.invalid", "argument.type")
    array_plan = (*array_args, "session.closed", "access.denied", "operation.cancelled",
                  "lookup.missing", "resource.memory")
    array_read = (*array_plan, "storage.missing", "storage.device", "io.error")
    for item in (Port, IndexRegion, ValueMap, ExecutionOutcome):
        add(item, item.__name__, errors=array_args)
    add(IndexRegion.select, "IndexRegion", errors=array_args)
    add(ContractRegistry.array_issues, "tuple[ArrayIssue]", errors=(*array_args, "lookup.missing"))
    add(Application.compare_arrays, "tuple[ArrayIssue]", "session",
        errors=(*array_args, "session.closed", "access.denied", "lookup.missing"), access="host_authorized")
    add(Application.trace_value, "tuple[ValueOrigin]", "session",
        errors=(*array_args, "session.closed", "access.denied", "lookup.missing", "operation.cancelled"),
        access="host_authorized")
    file_read = (*inspection, "journal.position", "argument.invalid", "argument.type",
                 "resource.memory", "operation.cancelled", "session.closed")
    file_write = (*publication, "journal.position", "argument.invalid", "argument.type",
                  "project.pending_edits", "resource.memory", "operation.cancelled")
    add(ProjectSession.publish_result, "ProjectState", "session", "position_bound_command_once",
        (*file_write, "lookup.missing"), access="write")
    add(SessionJournal.output_receipt, "JournalReceipt | None", "session",
        errors=(*inspection, "session.closed", "project.conflict", "argument.type",
                "argument.invalid", "operation.cancelled"), access="read_and_lock")
    add(SessionJournal.accept_output, "JournalReceipt", "session", "durable_output_once",
        (*navigation, "resource.memory", "operation.cancelled"), access="write")
    add(ArrayCatalog, "ArrayCatalog")
    add(ArrayCatalog.add, "None", publication="register_array", errors=array_args)
    add(ArrayCatalog.source, "ArraySource", errors=("lookup.missing", "argument.type"))
    add(Application.array_source, "ArraySource", "session", errors=(*array_args, "lookup.missing", "session.closed"))
    add(SessionJournal.save_project_file, "ProjectFileInfo.v1", "session", "create_or_compare_file",
        file_write, access="write")
    add(Application.open_project_file, "ProjectFile", errors=file_read, access="read")
    # Include the handoff from queue-owned results to caller-owned data.
    arguments = ("argument.type", "argument.invalid")
    managed = (*arguments, "session.closed")
    enqueue = (*managed, "resource.backpressure", "resource.memory")
    add(Resources, "Resources", errors=arguments)
    machine = ("resource.machine_profile", "resource.machine", "resource.busy", "io.error",
               "argument.invalid", "access.denied")
    add(MachineBudget, "MachineBudget", errors=arguments)
    add(MachineBudget.default, "MachineBudget", "process")
    add(MachineBudget.usage, "MachineUsage", "process", "reconcile_leases", machine)
    add(MachineBudget.refresh, "MachineUsage", "process", "refresh_budget", machine)
    add(WorkerLimits, "WorkerLimits", errors=arguments)
    add(WorkerLimits.capabilities, "dict")
    add(ProcessAdapter, "ProcessAdapter", errors=("argument.type",))
    worker = (*managed, "operation.cancelled", "resource.memory", "access.denied", "io.error", "unknown")
    add(ProcessAdapter.invoke, "object", "host", "return_result", worker, access="trusted_worker")
    add(LocalRuntime.prepare, "ProjectChange", "session", "preview_only",
        (*worker, "lookup.missing", "project.conflict"), access="host_authorized")
    add(BatchItem, "BatchItem")
    add(prepare_batch, "tuple[BatchResult]", "session", "candidate_per_item", worker,
        access="host_authorized")
    add(SceneNavigation, "SceneNavigation", "host", "own_scene_index", (*worker, "resource.busy"))
    add(SceneNavigation.close, "None", "host", "retire_scene_index", ("io.error",))
    add(ResourceHost, "ResourceHost", errors=arguments)
    add(ResourceHost.usage, "ResourceUsage")
    add(Application.resources, "ResourceGroup", "session", "create_group", managed)
    add(ResourceGroup.child, "ResourceGroup", "session", "create_group", managed)
    add(ResourceGroup.run, "object", "host", "return_result",
        (*machine, "argument.type", "resource.admission_timeout", "resource.memory",
         "operation.cancelled", "session.closed", "unknown"))
    external = ("resource.native_threads", "execution.external_exit", "operation.cancelled",
                "storage.missing", "argument.type", "unknown")
    add(ResourceGroup.run_blocks, "BlockReport", "host", "accept_per_block",
        (*machine, *external, "resource.admission_timeout", "resource.memory", "session.closed"))
    add(ExecutionContext.run_external, "ExternalRun", "host", "return_result",
        (*external, "argument.invalid", "access.denied", "io.error"), access="trusted_process")
    recording = (*managed, "recording.commit_unknown", "recording.corrupt", "io.error",
                 "storage.busy", "access.denied")
    registration = (*recording, "storage.full", "storage.quota", "resource.backpressure",
                    "operation.cancelled", "stream.gap", "stream.conflict")
    add(ResourceHost.recording_usage, "RecordingUsage", "host")
    add(ResourceGroup.recording, "StreamRecording", "session", "create_or_recover_recording",
        (*registration, "storage.missing", "storage.exists", "resource.busy", "resource.memory"),
        access="read_and_create")
    add(StreamRecording.offer, "int", "session", "register_or_replay",
        (*registration, "recording.disconnected"), access="write")
    add(StreamRecording.disconnect, "int", "session", "persist_disconnection", registration, access="write")
    add(StreamRecording.reconnect, "int", "session", "resume_at_registered", registration, access="write")
    add(StreamRecording.storage, "RecordingStorage", "session", errors=(*recording, "storage.missing"),
        access="read")
    add(StreamRecording.checkpoint, "int", "session", "seal_recording_segment", registration, access="write")
    add(StreamRecording.compression_status, "CompressionStatus", "session", errors=managed)
    add(StreamRecording.pause_compression, "None", "session", "pause_compression", managed)
    add(StreamRecording.resume_compression, "None", "session", "resume_compression", managed)
    add(StreamRecording.discard_compression_progress, "int", "session", "discard_private_copy",
        (*recording, "resource.busy", "storage.quota"), access="write")
    add(StreamRecording.request_plot, "int", "session", "replace_plot_request", managed)
    add(StreamRecording.request_compute, "int", "session", "queue_snapshot_work",
        (*managed, "resource.busy"), access="host_authorized")
    add(StreamRecording.cancel, "bool", "session", "cancel_stream_request", managed)
    add(StreamRecording.record_loss, "int", "session", "declare_loss_or_replay", registration, access="write")
    add(StreamRecording.read, "SampleBatch | StreamLoss", "host", errors=recording, access="read")
    add(StreamRecording.losses, "tuple[StreamLoss]", "host", errors=recording, access="read")
    add(StreamRecording.usage, "RecordingStatus", "session", errors=recording)
    add(StreamRecording.queue_status, "RecordingQueueStatus", "session", errors=recording)
    add(StreamRecording.wait_writable, "bool", "session", errors=recording)
    add(StreamRecording.poll, "tuple[StreamCompletion]", "session", "collect_and_dispatch",
        (*recording, "resource.machine"))
    add(StreamRecording.retry, "None", "session", "resume_delivery", recording)
    add(StreamRecording.confirm_archive, "None", "session", "confirm_external_delivery",
        registration, access="write")
    buffered = (*registration, "recording.disconnected", "resource.machine", "resource.machine_profile")
    add(StreamRecording.enqueue, "int", "session", "copy_volatile_packet", buffered, access="write")
    add(StreamRecording.capture, "int", "session", "copy_source_packet", buffered, access="write")
    add(StreamRecording.ingress_status, "RecordingIngressStatus", "session", errors=managed)
    add(StreamRecording.wait_registered, "bool", "session", errors=buffered)
    add(StreamRecording.retry_ingress, "None", "session", "retry_volatile_packet", buffered, access="write")
    add(StreamRecording.close, "None", "session", "close_recording", (*managed, "resource.backpressure"))
    add(ResourceGroup.memory_status, "GroupMemory.v1", "session")
    add(ResourceGroup.reserve, "Reservation", "session", "reserve_resources", (*managed, "resource.busy"))
    add(Reservation.close, "None", "session", "release_resources")
    add(ResourceGroup.close, "None", "session", "close_group")
    add(ResourceGroup.queue, "TaskManager", "session", "create_queue", managed)
    add(TaskManager.submit, "Task", "queue", "enqueue", enqueue)
    add(TaskManager.poll, "None", "queue", "collect_and_dispatch", ("resource.machine",))
    add(TaskManager.resources, "TaskResources", "queue")
    add(TaskManager.get, "Task", "queue", errors=("lookup.missing",))
    add(TaskManager.cancel, "Task", "queue", "request_cancel", ("argument.invalid", "lookup.missing"))
    add(TaskManager.retained_ids, "tuple[str]", "queue")
    add(TaskManager.take_result, "object", "host", "transfer_result", ("lookup.missing",))
    add(TaskManager.discard_result, "None", "queue", "discard_result")
    add(TaskManager.close, "None", "queue", "close_queue")
    add(ResourceGroup.buffer_pool, "BufferPool", "session", "create_pool", managed)
    add(BufferPool.writer, "BufferWriterContext", "session", "lease_buffers",
        ("resource.busy", "resource.backpressure", "resource.memory", "session.closed"))
    add(BufferSnapshot.readinto, "int", errors=arguments)
    add(BufferPool.close, "None", "session", "close_pool")
    add(ResourceGroup.prepared_cache, "PreparedCache", "session", "create_cache", managed)
    add(PreparedKey, "PreparedKey", errors=arguments)
    cache_read = (*managed, "resource.busy", "resource.memory", "access.denied", "operation.cancelled")
    add(PreparedCache.acquire, "PreparedContext", "session", "lease_data", cache_read, access="host_authorized")
    add(PreparedCache.usage, "PreparedUsage", "session")
    add(PreparedCache.close, "None", "session", "close_cache")
    add(ResourceGroup.data_cache, "DataCache", "session", "create_cache", managed)
    add(DataCache.bind, "SharedColumn", "session", errors=managed)
    add(DataCache.usage, "DataCacheUsage", "session")
    add(DataCache.close, "None", "session", "close_cache")
    add(SharedColumn.acquire, "ColumnContext", "session", "lease_data", cache_read, access="host_authorized")
    add(SharedColumn.derive, "PreparedContext", "session", "lease_data", cache_read, access="host_authorized")
    add(ResourceGroup.project_readers, "ProjectReaders", "session", "create_pool",
        ("argument.invalid", "session.closed"))
    add(ProjectReaders.open, "ProjectFile", "session", "lease_index", file_read, access="read")
    add(ProjectReaders.stats, "ProjectReadersInfo.v1", "session")
    add(ProjectReaders.trim_history, "int", "session", "evict_history", ("session.closed",))
    add(ProjectReaders.close, "None", "session", "close_readers")
    add(ProjectFile.index_history, "FileHistoryIndex.v1", publication="verified_index",
        errors=file_read, access="read")
    add(ProjectFile.index_history_async, "Task", publication="enqueue",
        errors=(*file_read, "resource.backpressure"), access="read")
    add(ProjectFile.history_window, "FileHistoryWindow.v1", errors=file_read, access="read")
    add(ProjectFile.verify_array, "ArrayVerification.v1", errors=(*file_read, "lookup.missing"), access="read")
    add(ProjectFile.info, "ProjectFileInfo.v1", errors=("session.closed",))
    add(ProjectFile.arrays, "ArrayDeclarations.v1", errors=("session.closed",))
    add(ProjectFile.grid, "GridSpec|None", errors=("session.closed", "lookup.missing", "argument.type"))
    add(ProjectFile.read_array, "ArraySlice", errors=(*file_read, "lookup.missing"), access="read")
    add(ProjectFile.verify, "ProjectFileInfo.v1", errors=file_read, access="read")
    add(ProjectFile.close, "None", publication="close_file")
    add(Application.restore_project_file, "ProjectFileRecovery.v1", publication="new_directory",
        errors=file_write, access="read_and_create")
    add(SessionJournal.collect_unused_blocks, "BlockCollection.v1", "session", "optional_delete",
        file_write, access="exclusive_storage")
    add(SessionJournal.resume_block_collection, "BlockCollection.v1", "session", "resume_delete",
        file_write, access="exclusive_storage")
    add(SessionJournal.repack_catalog, "JournalStorage.v1", "session", "catalog_replace",
        file_write, access="exclusive_storage")
    add(SessionJournal.array_store, "ChunkStore", "session", errors=("session.closed", "argument.invalid"))
    assembly_errors = (*array_read, "storage.full", "storage.read_only", "storage.quota")
    add(ChunkStore.assembly, "ContextManager[ChunkAssembly]", publication="private_scratch",
        errors=assembly_errors, access="write")
    add(ChunkAssembly.publish, "ChunkManifest", publication="verified_blocks",
        errors=assembly_errors, access="write")
    add(SessionJournal.stage_array, "ArraySource", "session", "register_array",
        (*array_read, "project.conflict"), access="read")
    for item in (ArrayDescriptor, ArraySource, ScientificAxis, ScientificDataDescriptor, GridSpec, GridContinuity):
        add(item, item.__name__, errors=array_args)
    grid_read = (*array_read, "array.incompatible")
    add(Application.grid_array, "GridArray", "session", "own_array_view", grid_read, access="host_authorized")
    add(GridArray.read, "GridWindow", errors=grid_read, access="host_authorized")
    add(GridArray.validate, "None", errors=grid_read, access="host_authorized")
    add(GridArray.source_cell, "tuple[RevisionRef,tuple[int]]", errors=array_plan, access="host_authorized")
    add(GridArray.sample_region, "tuple[slice]", errors=array_plan, access="host_authorized")
    add(GridArray.close, "None", publication="close_array_view")
    add(GridWindow.cell, "GridPoint", errors=array_args)
    add(Application.virtual_array, "VirtualArray", "session", "own_array_view",
        (*array_read, "array.incompatible"), access="host_authorized")
    for method in (ChunkedArray.begin_edit, VirtualArray.begin_edit):
        add(method, "ArrayDraft", errors=array_read, access="read")
    for method, result in ((VirtualArray.plan, "WindowPlan"), (VirtualArray.sample_region, "tuple[slice]"),
                           (ArrayDraft.plan, "SlicePlan"), (ArrayDraft.plan_patch, "SlicePlan"),
                           (ArrayDraft.plan_finalize, "FinalizePlan"), (ArrayDraft.proof, "BlockProof")):
        add(method, result, errors=array_plan, access="host_authorized")
    add(BlockProof.verify, "ChunkRef", errors=array_args)
    add(VirtualArray.read, "ArrayWindow", errors=array_read, access="read")
    add(VirtualArray.source_cell, "tuple[RevisionRef,tuple[int]]", errors=array_plan, access="host_authorized")
    add(VirtualArray.prepare_window, "WindowRequest", errors=array_plan, access="host_authorized")
    add(WindowRequest.read, "ArrayWindow", errors=array_read, access="host_authorized")
    add(ArrayDraft.read, "DraftSlice", errors=array_read, access="read")
    add(ArrayDraft.patched, "ArrayDraft", publication="stage_blocks", errors=assembly_errors, access="write")
    add(ArrayDraft.finalize, "tuple[ArrayDescriptor, ChunkManifest]", publication="verified_manifest",
        errors=array_read, access="read")
    add(Action, "Action", errors=("argument.type", "argument.invalid"))
    add(ActionRegistry.register, "None", "host", "memory",
        ("argument.type", "argument.invalid"), access="host_actions")
    add(SchemaDescriptor, "SchemaDescriptor", errors=("argument.type", "argument.invalid"))
    add(SchemaRegistry.register, "None", "host", "memory", ("argument.type", "argument.invalid"))
    add(SchemaRegistry.register_validator, "None", "host", "memory",
        ("argument.type", "argument.invalid", "lookup.missing"))
    add(CommandSession.history, "HistoryPage.v1", "session", errors=project_read)
    for call in (ProjectSession.apply, ProjectSession.restore, ProjectSession.undo, ProjectSession.redo):
        add(call, "ProjectState", "session", "durable_project_command_once",
            (*navigation, "project.pending_edits"), access="write")
    add(SessionJournal.accept_migration, "ProjectState", "session", "durable_migration_once",
        (*publication, "argument.type", "argument.invalid", "operation.cancelled"), access="write")
    add(SessionJournal.flush, "JournalWrite", "session", "replace_head", publication, access="write")
    add(SessionJournal.compact, "JournalWrite", "session", "replace_head", publication, access="write")
    add(SessionJournal.compact_with_preview_recovery, "JournalWrite", "session", "upgrade_previews_and_replace_head",
        (*navigation, "project.pending_edits", "checkpoint.durability_unknown", "operation.cancelled"),
        access="write")
    add(SessionJournal.close, "None", "session", "close_owned_application")
    for spec in (Calculation, SelectedInput, FromOutput, PlanDecision, PlanLimits, PlanStep,
                 ReusePolicy, Control, OutputGoal, Strategy):
        add(spec, spec.__name__, errors=("argument.type", "argument.invalid"))
    compute = ("access.denied", "project.conflict", "session.closed", "operation.cancelled",
               "lookup.missing", "argument.type", "argument.invalid", "array.incompatible",
               "resource.memory", "storage.missing", "io.error")
    plan_errors = tuple(dict.fromkeys((*navigation, *compute, "workflow.limit", "journal.position",
                                      "resource.busy", "resource.machine", "resource.admission_timeout")))
    add(ReusableMethod, "ReusableMethod", "session", errors=("argument.invalid",))
    add(ReusableMethod.prepare, "ProjectChange", "session", "preview_only", compute, access="host_authorized")
    add(ReusableMethod.clear, "None", "session", "clear_reuse_index")
    add(IncrementalWorkflow, "IncrementalWorkflow", "session", errors=("argument.type", "argument.invalid"))
    add(IncrementalWorkflow.run, "IncrementalResult", "session", "command_per_step", compute,
        access="host_authorized")
    add(Application.workflow_cache, "WorkflowCache", "session", "own_workflow_cache", plan_errors,
        access="read_and_create")
    add(WorkflowCache.usage, "WorkflowCacheUsage", "session", errors=("io.error",), access="read")
    add(WorkflowCache.clear, "None", "session", "evict_disposable_state", ("session.closed", "io.error"),
        access="write")
    add(WorkflowCache.close, "None", "session", "close_workflow_cache")
    add(Application.adaptive_workflow, "AdaptiveWorkflow", "session", "create_or_resume_plan",
        plan_errors, access="read_and_lock")
    for call, result, effect in (
            (AdaptiveWorkflow.run, "PlanState", "durable_plan_transitions"),
            (AdaptiveWorkflow.retry, "PlanState", "retry_interrupted_step"),
            (AdaptiveWorkflow.refine, "QualityReport", "durable_quality_reviews"),
            (AdaptiveWorkflow.request_decision, "DecisionRequest", "persist_question"),
            (AdaptiveWorkflow.decide, "DecisionRecord", "persist_decision"),
            (AdaptiveWorkflow.cancel, "PlanState", "cancel_plan"),
            (AdaptiveWorkflow.discard, "PlanState", "retire_interrupted_branch")):
        add(call, result, "session", effect, plan_errors, access="write")
    add(ResourceScope.status, "ScopeStatus.v1", "session")
    add(ProjectStore.create, "ProjectState", "session", "memory", ("argument.invalid",))
    add(ProjectStore.current, "ProjectState", "session", errors=("lookup.missing",))
    add(ProjectStore.object_id, "ObjectId", "session")
    add(ProjectChange, "ProjectChange")
    add(CommandSession.apply, "ProjectState", "session", "command_once",
        ("project.conflict", "session.closed", "argument.invalid", "access.denied"), access="host_authorized")
    add(CommandSession.subscribe, "EventSubscription", "subscriber",
        errors=("bookmark.history", "argument.invalid", "session.closed"))
    add(CommandSession.resume, "EventSubscription", "subscriber", errors=resume)
    add(CommandSession.events, "tuple[ProjectChanged]", "session", errors=("bookmark.history",))
    add(EventSubscription.poll, "tuple[ProjectChanged]", "subscriber", "advance_cursor")
    add(EventSubscription.bookmark, "Bookmark.v1", "subscriber", errors=("bookmark.legacy",))
    add(EventSubscription.close, "None", "subscriber", "close_subscription")
    add(EventCursor.encode, "bytes")
    add(EventCursor.decode, "EventCursor", errors=("argument.invalid",))
    for value in (ObjectRevision, ProjectRevision, Snapshot, RevisionId, RevisionRef, SchemaRef):
        add(value, value.__name__, module="scientific_core")
    add(operation_template, "dict")
    add(build_contract, "OperationContract", errors=("argument.invalid", "lookup.missing"))
    add(validate_contract, "OperationContract", errors=("argument.invalid", "lookup.missing"))
    add(compose, "Workflow", errors=("argument.invalid", "lookup.missing"), access="host_actions")
    add(sdk_diagnostic, "Diagnostic.v1", module="scientific_core.sdk")
    add(sdk_manifest, "Manifest.v1", module="scientific_core.sdk")
    add(compare_sdk, "CompatibilityReport.v1", errors=("argument.invalid",), module="scientific_core.sdk")
    add(require_sdk, "None", errors=("sdk.incompatible", "argument.invalid"), module="scientific_core.sdk")
    return {"format": 1, "profile": "local-project", "version": 1, "api_version": API_VERSION,
            "formats": {"session": "1-8", "state": "1-8", "cursor": "SC1",
                        "array_semantics": "1-2", "value_maps": "1", "array_grid": "1",
                        "bookmark": "json-v1", "receipt": "json-v1",
                        "project_status": "v1", "history_page": "v1", "action_catalog": "v1",
                        "preview_recovery": "1-3", "array_tree": "chunk-tree-v1", "project_file": "SCPROJ01",
                        "journal_arrays": "catalog-v1", "segmented_catalog": "catalog-v2",
                        "array_catalog_id": "sha256-v1", "result_layout": "external-result-layout-v1"},
            "operations": operations, "diagnostics": dict(_ACTIONS)}


def _validate(document):
    from inspect import Parameter, Signature
    if (type(document) is not dict or type(document.get("format")) is not int or document["format"] != 1
            or type(document.get("profile")) is not str or not document["profile"]
            or any(type(document.get(k)) is not int or document[k] < 1 for k in ("version", "api_version"))
            or any(type(document.get(k)) is not dict or not document[k]
                   for k in ("formats", "diagnostics", "operations"))):
        raise ValueError("Invalid SDK manifest.")
    for field in ("formats", "diagnostics"):
        if not all(type(v) is str and v for pair in document[field].items() for v in pair):
            raise ValueError("Invalid SDK metadata.")
    kinds = {k: getattr(Parameter, k) for k in
             ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD", "VAR_POSITIONAL", "KEYWORD_ONLY", "VAR_KEYWORD")}
    for name, row in document["operations"].items():
        if (type(name) is not str or not name or type(row) is not dict
                or any(type(row.get(k)) is not str or not row[k] for k in ("result", "publication", "owner", "access"))
                or type(row.get("parameters")) is not list or type(row.get("errors")) is not list
                or any(type(k) is not str or k not in document["diagnostics"] for k in row["errors"])):
            raise ValueError("Invalid SDK operation.")
        params = []
        for p in row["parameters"]:
            if (type(p) is not dict or type(p.get("name")) is not str or type(p.get("kind")) is not str
                    or p["kind"] not in kinds or ("default" in p and type(p["default"]) is not str)):
                raise ValueError("Invalid SDK parameter.")
            params.append(Parameter(p["name"], kinds[p["kind"]], default=p.get("default", Parameter.empty)))
        Signature(params)  # Reject duplicates, illegal parameter order and invalid defaults.


def compare_sdk(required, available=None):
    """Check a saved client contract against this installation or an exported candidate.

    Compare declared behavior and call shapes. A positive report still requires
    replay of the client's actual files and commands.
    """
    if available is None:
        available = sdk_manifest()
    _validate(required)
    _validate(available)
    issues = []

    def issue(code, target):
        issues.append({"code": code, "target": target})

    for field in ("profile", "version", "api_version"):
        if required[field] != available[field]:
            issue(field + "_changed", field)
    for field, code in (("formats", "format_changed"), ("diagnostics", "diagnostic_changed")):
        for key, value in required[field].items():
            if (field == "formats" and key == "preview_recovery" and value == "1-2"
                    and available[field].get(key) == "1-3"):
                continue  # Legacy files remain readable. Unproven array bindings cannot be reused.
            if (field == "formats" and (key, value) in (("state", "1-7"), ("session", "1-4"))
                    and available[field].get(key) == "1-8"):
                continue  # The reader still supports the previous range.
            if available[field].get(key) != value:
                issue(code, key)
    for name, old in required["operations"].items():
        new = available["operations"].get(name)
        if new is None:
            issue("operation_removed", name)
            continue
        for field in ("result", "publication", "owner", "access"):
            if old[field] != new[field]:
                issue(field + "_changed", name)
        if set(old["errors"]) != set(new["errors"]):
            issue("errors_changed", name)
        before = {p["name"]: p for p in old["parameters"]}
        after = {p["name"]: p for p in new["parameters"]}
        for key, p in before.items():
            current = after.get(key)
            target = name + "." + key
            if current is None:
                issue("parameter_removed", target)
            elif p["kind"] != current["kind"]:
                issue("kind_changed", target)
            elif p.get("default") != current.get("default"):
                issue("default_changed", target)
        for key, p in after.items():
            if key not in before and "default" not in p and not p["kind"].startswith("VAR_"):
                issue("parameter_required", name + "." + key)
        positions = [key for key, p in before.items() if p["kind"].startswith("POSITIONAL")]
        if positions != list(after)[:len(positions)]:
            issue("position_changed", name)
    issues.sort(key=lambda i: (i["target"], i["code"]))
    return {"compatible": not issues, "issues": issues}
