"""Experimental local metadata queries and dense array reads."""

from .arrays import ArrayDescriptor, ArrayRegion, ArraySlice, ChunkedArray, SlicePlan, SlicedInput, read_many
from .array_edit import ArrayDraft, BlockProof, DraftSlice, FinalizePlan
from .semantics import ArrayIssue, ArrayMismatch, GridSpec, ScientificAxis, ScientificDataDescriptor
from .buffers import BufferPool, BufferSnapshot
from .virtual import ArrayCatalog, ArraySource, ArrayWindow, VirtualArray, WindowPart, WindowPlan, WindowRequest, WindowUsage
from .grids import GridArray, GridContinuity, GridError, GridPoint, GridSeam, GridWindow
from .window_delta import WindowCursor, WindowDelta, WindowPatch
from .series import NumericColumn, SeriesCurve, SeriesWindow, TimeSeries, UniformAxis
from .shared import DataCache, DataCacheUsage, SharedColumn
from .reductions import ReductionBatch
from .streams import BlockStream, StreamBlock, StreamConflict, StreamGap, StreamUsage
from .fifo import SampleBatch, StreamingBuffer, StreamSnapshot, StreamStats
from .chains import BlockInput, ChainResult, StepBlock, StreamChain, StreamStep
from .scheduling import StreamCompletion, StreamLoad, StreamScheduler
from .recording import StreamRecording, RecordingStatus
from .record_ingress import IngressSizing, RecordingIngressStatus, SourceBufferStatus
from .record_segments import RecordingStorage
from .record_compression import CompressionStatus, CompressionResult
from .record_log import StreamLoss, RecordingCorrupt, RecordingIOError
from .access import (DATA_ACCESS, DataAccessError, DataConnection, DataProvider, DataSource,
                     DataTransaction, GenerationConflict, SQLiteProvider)
from .receipts import (CommitUnknown, ReceiptConnection, ReceiptConflict, ReceiptUnavailable,
                       WriteReceipt, WriteResult)

from .metadata import (
    IndexUnavailable, InvalidCursor, MetadataIndex, MetadataPage, MetadataQuery,
    MetadataRow, MetadataSummary, MetadataUpdate,
)

__all__ = [
    "GridArray", "GridContinuity", "GridError", "GridPoint", "GridSeam", "GridSpec", "GridWindow",
    "ArrayDraft", "BlockProof", "DraftSlice", "FinalizePlan", "ArrayIssue", "ArrayMismatch", "ScientificAxis", "ScientificDataDescriptor",
    "BufferPool", "BufferSnapshot",
    "ArrayCatalog", "ArraySource", "ArrayWindow", "VirtualArray", "WindowPart", "WindowPlan", "WindowRequest", "WindowUsage",
    "WindowCursor", "WindowDelta", "WindowPatch",
    "DATA_ACCESS", "DataAccessError", "DataConnection", "DataProvider", "DataSource",
    "DataTransaction", "GenerationConflict", "SQLiteProvider",
    "CommitUnknown", "ReceiptConnection", "ReceiptConflict", "ReceiptUnavailable", "WriteReceipt", "WriteResult",
    "BlockStream", "StreamBlock", "StreamConflict", "StreamGap", "StreamUsage",
    "SampleBatch", "StreamingBuffer", "StreamSnapshot", "StreamStats",
    "BlockInput", "ChainResult", "StepBlock", "StreamChain", "StreamStep",
    "StreamCompletion", "StreamLoad", "StreamScheduler",
    "StreamRecording", "RecordingStatus", "RecordingIngressStatus", "IngressSizing", "SourceBufferStatus",
    "RecordingStorage", "StreamLoss", "RecordingCorrupt", "RecordingIOError",
    "CompressionStatus", "CompressionResult",
    "NumericColumn", "SeriesCurve", "SeriesWindow", "TimeSeries", "UniformAxis",
    "DataCache", "DataCacheUsage", "SharedColumn", "ReductionBatch",
    "ArrayDescriptor", "ArrayRegion", "ArraySlice", "ChunkedArray", "SlicePlan", "SlicedInput", "read_many",
    "IndexUnavailable", "InvalidCursor", "MetadataIndex", "MetadataPage",
    "MetadataQuery", "MetadataRow", "MetadataSummary", "MetadataUpdate",
]
