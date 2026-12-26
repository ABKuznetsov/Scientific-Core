"""Experimental ordered execution for one project and one trusted method release."""
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import dataclass

from .. import platform_resources
from ..identity.keys import _check_identifier
from ..plugins import Selection
from ..project import ProjectChange
from ..revisions import Snapshot
from ..transport.memory import _task_memory
from . import ExecutionContext, InvocationResult, ProcessAdapter
from .adapters import _invoke
from .context import _active
from .external import _ThreadProbe, _configure_worker
from .worker_files import worker_files


@dataclass(frozen=True, slots=True)
class BatchItem:
    run_id: str
    inputs: tuple
    parameters: Snapshot


@dataclass(frozen=True, slots=True)
class BatchResult:
    run_id: str
    change: ProjectChange | None
    error: str | None


def _serve(channel, handler, limits, files, group, width):
    try:
        platform_resources.join_worker_tree(group)
        if width is not None:
            _configure_worker(width)
        if limits is not None:
            platform_resources.apply_posix(limits)
        while True:
            message = channel.recv()
            if message is None:
                return
            inputs, parameters, timeout, slots, memory_bytes = message
            try:
                with _task_memory(None, memory_bytes), worker_files(files):
                    context = ExecutionContext(timeout=timeout, slots=slots)
                    value = _invoke(handler, inputs, parameters, context)
                    reply = (value, context.warnings, None)
            except Exception as error:
                reply = (None, (), f"{type(error).__name__}: {error}")
            channel.send(reply)
    finally:
        channel.close()


@contextmanager
def _worker(handler, limits, budget):
    from multiprocessing import get_context

    ctx = get_context("spawn")
    requested, files = limits._split() if limits is not None else (None, None)
    with budget._worker_slots(), platform_resources.worker_tree(requested, budget) as (attach, group):
        host, worker = ctx.Pipe()
        probe = _ThreadProbe(budget, budget.slots)
        width = budget.slots if probe.admission is not None else None
        child = ctx.Process(target=_serve, args=(worker, handler, None if attach else requested, files, group, width))
        try:
            child.start()
            worker.close()
            # The worker blocks on recv until the parent admits the first item.
            if attach is not None:
                attach(child.sentinel)
            yield host, probe, child.pid
            host.send(None)
            child.join(0.5)
        finally:
            if child.pid is not None:
                if child.is_alive():
                    child.terminate()
                child.join(0.5)
                if child.is_alive():
                    child.kill()
                    child.join()
                probe.finish()
            child.close()
            worker.close()
            host.close()


def prepare_batch(runtime, project_id, selection, items, *, timeout=None, cancelled=None, limits=None, on_result=None):
    """Return one candidate or error per input. Fatal IPC, deadline and cancellation abort the batch."""

    if type(selection) is not Selection or type(items) is not tuple:
        raise TypeError("Expected an exact selection and a tuple of BatchItem values.")
    seen = set()
    for item in items:
        if type(item) is not BatchItem:
            raise TypeError("Expected BatchItem.")
        _check_identifier(item.run_id, "Run ID")
        if item.run_id in seen:
            raise ValueError("Duplicate run ID in batch.")
        seen.add(item.run_id)
    adapter = ProcessAdapter(limits=limits)
    budget = ExecutionContext(timeout=timeout, cancelled=cancelled, parent=_active.get())
    results = []
    channel = None
    with ExitStack() as stack:
        for item in items:
            budget.checkpoint()
            try:
                request = runtime.capture(project_id, item.run_id, selection, item.inputs, item.parameters, adapter=adapter)
            except (PermissionError, ValueError, KeyError, TypeError) as error:
                result = BatchResult(item.run_id, None, f"{type(error).__name__}: {error}")
                results.append(result)
                if on_result is not None:
                    copy_context().run(on_result, result)
                continue
            if channel is None:
                handler = request.handler
                channel, probe, pid = stack.enter_context(_worker(handler, limits, budget))
                budget.checkpoint()
            elif request.handler != handler:
                raise RuntimeError("Handler changed during batch execution.")
            with budget._lend_memory() as memory_bytes:
                channel.send((request.values, request.data.parameters, budget.remaining, budget.slots, memory_bytes))
                probe.observe_worker(pid)
                while not channel.poll(0.02):
                    budget.checkpoint()
                    probe.observe_worker(pid)
                try:
                    value, warnings, error = channel.recv()
                except EOFError as failure:
                    raise RuntimeError("Batch worker exited without a result.") from failure
            budget.checkpoint()
            change = None
            if error is None:
                try:
                    change = runtime.finish(InvocationResult(request, value, warnings))
                except (ValueError, KeyError, TypeError) as failure:
                    error = f"{type(failure).__name__}: {failure}"
            result = BatchResult(item.run_id, change, error)
            results.append(result)
            if on_result is not None:
                copy_context().run(on_result, result)
    budget.checkpoint()
    return tuple(results)
