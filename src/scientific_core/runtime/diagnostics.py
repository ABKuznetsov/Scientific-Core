"""Opt-in phase measurements for local calls, queues and child processes."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from time import perf_counter_ns
from threading import RLock

from ..identity.keys import _check_identifier


@dataclass(slots=True)
class _Phase:
    calls: int = 0
    failures: int = 0
    elapsed_ns: int = 0
    manifests: int = 0
    proofs: int = 0
    blocks: int = 0
    mapped_blocks: int = 0
    mapped_bytes: int = 0
    stored_bytes: int = 0
    decoded_bytes: int = 0
    packed_bytes: int = 0
    batch_requests: int = 0
    batch_block_uses: int = 0
    batch_unique_blocks: int = 0
    batch_staging_bytes: int = 0
    batch_copy_bytes: int = 0
    reused_plot_columns: int = 0
    reused_plot_points: int = 0
    vertex_bytes_written: int = 0
    vertex_bytes_copied: int = 0
    written_blocks: int = 0
    reused_blocks: int = 0
    written_bytes: int = 0
    serialized_bytes: int = 0
    executed_steps: int = 0
    reused_steps: int = 0
    queue_ns: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    aggregated_rows: int = 0
    query_rows: int = 0
    shared_windows: int = 0
    window_reused_bytes: int = 0
    window_update_bytes: int = 0
    logical_hash_bytes: int = 0
    patch_copy_bytes: int = 0
    tree_nodes: int = 0
    tree_checks: int = 0
    progress_updates: int = 0
    coalesced_updates: int = 0
    granted_slots: int = 0
    granted_bytes: int = 0
    received_bytes: int = 0
    prepared_hits: int = 0
    prepared_misses: int = 0
    receipt_replays: int = 0
    commit_unknown: int = 0
    verified_bytes: int = 0
    cleanup_deferred: int = 0


_current = ContextVar("scientific_trace", default=None)


def _trace_id():
    active = _current.get()
    return active[0]._id if active else None


class ExecutionTrace:
    """One host-assigned correlation ID. Durations include nested operations."""

    def __init__(self, trace_id):
        _check_identifier(trace_id, "Trace ID")
        self._id = trace_id
        self._phases = {}
        self._lock = RLock()
        self._token = None

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("Trace is already active.")
        self._token = _current.set((self, "other"))
        return self

    def __exit__(self, *exc):
        _current.reset(self._token)
        self._token = None

    @staticmethod
    @contextmanager
    def stage(name):
        """Time a host-defined stage in the current trace, including nested work."""
        _check_identifier(name, "Stage")
        with _phase("stage." + name):
            yield

    def report(self):
        with self._lock:
            return {"trace_id": self._id, "phases": {k: asdict(v) for k, v in self._phases.items()}}

    def _merge(self, child):
        self._merge_report(child.report())

    def _merge_report(self, report):
        if report["trace_id"] != self._id:
            raise ValueError("Mismatched execution trace.")
        with self._lock:
            for name, counters in report["phases"].items():
                phase = self._get(name)
                for key, value in counters.items():
                    setattr(phase, key, getattr(phase, key) + value)

    def _get(self, name):
        with self._lock:
            if name not in self._phases:
                self._phases[name] = _Phase()
            return self._phases[name]

    @contextmanager
    def _measure(self, name):
        phase = self._get(name)
        phase.calls += 1
        token = _current.set((self, name))
        start = perf_counter_ns()
        try:
            yield
        except BaseException:
            phase.failures += 1
            raise
        finally:
            phase.elapsed_ns += perf_counter_ns() - start
            _current.reset(token)


def _phase(name):
    active = _current.get()
    return nullcontext() if active is None else active[0]._measure(name)


def _counters():
    active = _current.get()
    return None if active is None else active[0]._get(active[1])


def _queued_trace():
    active = _current.get()
    return None if active is None else (active[0], perf_counter_ns())


@contextmanager
def _worker_trace(ticket):
    if ticket is None:
        yield
        return
    parent, submitted = ticket
    child = ExecutionTrace(parent._id)
    try:
        with child, _phase("worker"):
            _counters().queue_ns = perf_counter_ns() - submitted
            yield
    finally:
        parent._merge(child)
