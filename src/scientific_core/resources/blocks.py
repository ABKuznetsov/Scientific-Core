"""One grant per bounded span. Only a completed span reaches its owner."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from time import perf_counter_ns

from .execution import NativeUsage
from .policy import _number
from ..runtime.diagnostics import _phase


@dataclass(frozen=True, slots=True)
class BlockReport:
    items: int
    blocks: int
    min_slots: int
    max_slots: int
    admission_ns: int
    compute_ns: int
    transfer_ns: int
    release_ns: int
    accept_ns: int
    elapsed_ns: int
    native: NativeUsage | None = None


def run_blocks(group, count, compute, accept, request, transfer, start, block_size, max_items,
               target_ms, workload, min_slots, admission_timeout, timeout, cancelled):
    if (type(count) is not int or count < 0 or type(start) is not int or not 0 <= start <= count
            or type(max_items) is not int or max_items < 1
            or block_size is not None and (type(block_size) is not int or not 1 <= block_size <= max_items)):
        raise ValueError("Invalid input range or block size.")
    if (not callable(compute) or not callable(accept) or transfer is not None and not callable(transfer)
            or cancelled is not None and not callable(cancelled)):
        raise TypeError("Expected synchronous block handlers.")
    _number(target_ms, positive=True)
    if target_ms > 1000:
        raise ValueError("Block target exceeds one second.")
    target = max(1, int(target_ms * 1_000_000))
    size = block_size or 1
    first = start
    blocks = low = high = 0
    admission = compute_time = transfer_time = release = acceptance = 0
    native = None
    started = perf_counter_ns()

    def execute(ctx):
        entered = perf_counter_ns()
        slots = ctx.slots
        with _phase("block_compute"):
            result = compute(ctx, first, stop)
        done = perf_counter_ns()
        if transfer is not None:
            ctx.checkpoint()
            with _phase("block_transfer"):
                result = transfer(ctx, first, stop, result)
        moved = perf_counter_ns() if transfer is not None else done
        return result, slots, entered, done, moved, ctx._io.admission.native

    while first < count:
        stop = min(count, first + size)
        submitted = perf_counter_ns()
        result, slots, entered, done, moved, usage = group.run(
            execute, request=request, min_slots=min_slots, timeout=timeout, cancelled=cancelled,
            admission_timeout=admission_timeout, workload=workload)
        released = perf_counter_ns()
        # The owner may commit, request another grant or stop the group here.
        if cancelled is not None and cancelled():
            raise CancelledError("Block cancelled before acceptance.")
        with _phase("block_accept"):
            accept(first, stop, result)
        accepted = perf_counter_ns()
        del result
        if usage is not None:
            native = native._merge(usage) if native else usage
        admission += entered - submitted
        compute_time += done - entered
        transfer_time += moved - done
        release += released - moved
        acceptance += accepted - released
        blocks += 1
        low = min(low, slots) if low else slots
        high = max(high, slots)
        if block_size is None:
            # The target concerns time holding the grant, not queue or consumer latency.
            size = max(1, min(max_items, size * 4, target * (stop - first) // max(1, moved - entered)))
        first = stop
    return BlockReport(count - start, blocks, low, high, admission, compute_time, transfer_time,
                       release, acceptance, perf_counter_ns() - started, native)
