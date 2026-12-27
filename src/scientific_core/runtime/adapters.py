"""Local and spawned execution for trusted, importable Python handlers."""

from contextlib import ExitStack
from dataclasses import dataclass, fields
from types import FunctionType

from .. import platform_resources
from ..plugins import PluginHost, Selection
from ..plugins.package import _read_package, SDK_API
from ..transport.memory import _task_memory
from typing import Protocol

from .context import ExecutionContext, ExecutionTimeout
from .external import _ThreadProbe, _configure_worker
from .diagnostics import ExecutionTrace, _current, _phase
from .worker_files import WorkerFileLimitExceeded, worker_files


class RuntimeAdapter(Protocol):
    def invoke(self, handler, inputs, parameters, context: ExecutionContext): ...


def _worker_reply(channel, label):
    """A closed Windows pipe can fail in poll before recv reports EOF."""
    try:
        if channel.poll(0.02):
            return channel.recv()
    except (EOFError, BrokenPipeError, ConnectionResetError) as error:
        raise RuntimeError(f"{label} exited without a result.") from error
    return None


def _invoke(handler, inputs, parameters, context):
    from . import ExecutionOutcome

    def invoke():
        result = handler(inputs, parameters)
        if not isinstance(result, ExecutionOutcome):
            result = tuple(result)
        return result

    return context._run(invoke)


class DirectAdapter:
    invoke = staticmethod(_invoke)


@dataclass(frozen=True)
class PackageMethod:
    selection: Selection
    artifact: bytes

    def __call__(self, inputs, parameters):
        manifest, release, source = _read_package(self.artifact)
        target = self.selection.capability
        if release != self.selection.release or manifest.sdk_api != SDK_API or target.contract not in manifest.contracts:
            raise ValueError("Worker package does not match the selected release and contract.")
        extension = PluginHost._load_module(release, source)
        matches = [handler for cap, handler in extension.methods if cap == target]
        if len(matches) != 1:
            raise ValueError("Worker could not resolve the exact package method.")
        return matches[0](inputs, parameters)


@dataclass(frozen=True, slots=True)
class WorkerLimits:
    """Trusted worker ceilings. Use file_scope="python" for portable Python stream quotas."""
    cpu_seconds: int | None = None
    open_files: int | None = None
    file_size_bytes: int | None = None
    job_memory_bytes: int | None = None
    active_processes: int | None = None
    file_scope: str = "os"

    def __post_init__(self):
        if type(self.file_scope) is not str or self.file_scope not in ("os", "python"):
            raise ValueError("Expected file_scope 'os' or 'python'.")
        requested = self._requested()
        if not requested:
            raise ValueError("Specify at least one worker limit.")
        if any(type(n) is not int or n < 1 for n in requested.values()):
            raise ValueError("Worker limits must be positive integers.")
        if self.file_scope == "python" and not any(k in requested for k in platform_resources.FILE_LIMITS):
            raise ValueError("Python file scope requires a file limit.")

    def _requested(self):
        return {f.name: value for f in fields(self)
                if f.name != "file_scope" and (value := getattr(self, f.name)) is not None}

    def _split(self):
        system = self._requested()
        streams = {}
        if self.file_scope == "python":
            streams = {k: system.pop(k) for k in platform_resources.FILE_LIMITS if k in system}
        return system, streams

    @staticmethod
    def capabilities():
        return platform_resources.capabilities()


def _worker(channel, group, timeout, slots, memory_bytes, handler, inputs, parameters, limits, files, trace_id, gate,
            managed):
    try:
        platform_resources.join_worker_tree(group)
        try:
            if gate.recv_bytes(1) != b"1":
                return
        except EOFError:
            return
        if managed:
            _configure_worker(slots)
        if limits is not None:
            platform_resources.apply_posix(limits)
        with _task_memory(None, memory_bytes), worker_files(files):
            context = ExecutionContext(cancelled=gate.poll, timeout=timeout, slots=slots,
                                       progress=lambda value: channel.send(("progress", value)),
                                       partial=lambda value: channel.send(("partial", value)),
                                       diagnostic=lambda msg: channel.send(("warning", msg)))
            if trace_id is None:
                result = _invoke(handler, inputs, parameters, context)
            else:
                trace = ExecutionTrace(trace_id)
                try:
                    with trace, _phase("process_method"):
                        result = _invoke(handler, inputs, parameters, context)
                finally:
                    channel.send(("trace", trace.report()))
        # A buffered write can still fail while closing the worker's streams.
        channel.send(("result", result))
    except WorkerFileLimitExceeded as error:
        channel.send(("file_limit", (error.resource, error.limit, error.requested)))
    except BaseException as error:
        channel.send(("error", (type(error).__name__, str(error))))
    finally:
        gate.close()
        channel.close()


class ProcessAdapter:
    """One spawned interpreter per call. Host validation and publication remain local."""

    def __init__(self, *, limits=None):
        if limits is not None and type(limits) is not WorkerLimits:
            raise TypeError("Expected WorkerLimits.")
        self.limits = limits

    def invoke(self, handler, inputs, parameters, context):
        if not isinstance(handler, PackageMethod) and (type(handler) is not FunctionType
                or handler.__qualname__ != handler.__name__ or handler.__name__ == "<lambda>"):
            raise TypeError("Process execution needs an importable module-level function.")
        context.checkpoint()
        limits, files = self.limits._split() if self.limits is not None else (None, None)
        with context._worker_slots(), context._lend_memory() as memory_bytes, ExitStack() as stack:
            attach, group = stack.enter_context(platform_resources.worker_tree(limits, context))
            return self._invoke_process(handler, inputs, parameters, context, memory_bytes,
                                        None if attach else limits, files, attach, group, stack)

    def _invoke_process(self, handler, inputs, parameters, context, memory_bytes, limits, files, attach, group, stack):
        from multiprocessing import get_context

        ctx = get_context("spawn")
        receive, send = ctx.Pipe(duplex=False)
        stack.callback(receive.close)
        stack.callback(send.close)
        # Closing the writer also signals cancellation, without a shared
        # mutex that a process killed by the OS could leave locked.
        gate, release = ctx.Pipe(duplex=False)
        stack.callback(gate.close)
        stack.callback(release.close)
        active = _current.get()
        trace_id = active[0]._id if active else None
        probe = _ThreadProbe(context, context.slots)
        child = ctx.Process(target=_worker, args=(send, group, context.remaining, context.slots,
                                                 memory_bytes, handler, inputs, parameters, limits, files, trace_id, gate,
                                                 probe.admission is not None))
        try:
            context.checkpoint()
            child.start()
            send.close()
            gate.close()
            if attach is not None:
                # On Windows the multiprocessing sentinel is the process HANDLE.
                attach(child.sentinel)
            context.checkpoint()
            release.send_bytes(b"1")
            while True:
                context.checkpoint()
                probe.observe_worker(child.pid)
                reply = _worker_reply(receive, "Worker")
                if reply is not None:
                    kind, value = reply
                    if kind == "trace" and active:
                        active[0]._merge_report(value)
                    elif kind == "progress":
                        context.report(value)
                    elif kind == "partial":
                        context.preview(value)
                    elif kind == "warning":
                        context.warn(value)
                    elif kind == "result":
                        context.checkpoint()
                        return value
                    elif kind == "file_limit":
                        raise WorkerFileLimitExceeded(*value)
                    elif kind == "error":
                        if value[0] == "ExecutionTimeout":
                            raise ExecutionTimeout(value[1])
                        if value[0] == "TimeoutError":
                            raise TimeoutError(value[1])
                        raise RuntimeError(f"Worker {value[0]}: {value[1]}")
                elif not child.is_alive():
                    raise RuntimeError(f"Worker exited with status {child.exitcode}.")
        finally:
            release.close()
            if child.pid is not None:
                child.join(0.2)
                if child.is_alive():
                    child.terminate()
                    child.join(0.5)
                if child.is_alive():
                    child.kill()
                    child.join()
                probe.finish()
            child.close()
