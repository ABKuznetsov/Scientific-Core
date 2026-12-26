"""Supervised local commands. Only the child receives the native library limits."""
from dataclasses import dataclass
import os
from time import perf_counter_ns

from .. import platform_resources


@dataclass(frozen=True, slots=True)
class ExternalRun:
    limit: int
    peak_threads: int | None
    samples: int
    elapsed_ns: int

    @property
    def exceeded(self):
        return self.peak_threads is not None and self.peak_threads > self.limit


class NativeThreadLimit(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("External worker exceeded its native thread budget.")


class ExternalProcessError(RuntimeError):
    def __init__(self, returncode, report):
        self.returncode = returncode
        self.report = report
        super().__init__(f"External worker exited with status {returncode}.")


_LIMITS = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
           "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS")


def _limits(env, width):
    """Preserve narrower positive ceilings. Flatten nested teams to a single level."""
    result = {"OMP_MAX_ACTIVE_LEVELS": "1"}
    for key in _LIMITS:
        raw = env.get(key, "").strip()
        try:
            cap = int(raw)
        except ValueError:
            cap = 0
        result[key] = str(min(cap, width) if cap > 0 else width)
    return result


def _environment(env, width):
    child = dict(os.environ if env is None else env)
    if any(type(k) is not str or type(v) is not str for k, v in child.items()):
        raise TypeError("Expected text environment keys and values.")
    if os.name == "nt":
        child = {k.upper(): v for k, v in child.items()}
    child.update(_limits(child, width))
    return child


def _configure_worker(width):
    """Only call at the entry point of a private spawned interpreter."""
    os.environ.update(_limits(os.environ, width))


class _ThreadProbe:
    def __init__(self, context, width):
        self.admission = getattr(context._io, "admission", None)
        self.width = width
        self.peak = None
        self.samples = 0
        self.started = perf_counter_ns()
        self.next_sample = self.started

    def observe_worker(self, pid):
        # Existing adapters observe without aborting legacy methods. Keep IPC
        # polling independent of potentially expensive OS snapshots.
        now = perf_counter_ns()
        if self.admission is not None and now >= self.next_sample:
            self.next_sample = now + 50_000_000
            self.sample(pid)

    def sample(self, pid):
        count = platform_resources.process_threads(pid)
        if count is not None:
            self.samples += 1
            self.peak = max(count, self.peak or 0)
            return count > self.width
        return False

    def report(self):
        return ExternalRun(self.width, self.peak, self.samples, perf_counter_ns() - self.started)

    def finish(self):
        if self.admission is not None:
            self.admission.record_external(self.report())


def run_external(ctx, argv, threads, env, cwd, stdout, stderr, interval, strict):
    """Use arguments directly. No shell, buffered pipes, user callbacks or result publication."""
    import subprocess
    from ..resources.policy import _number

    _number(interval, positive=True)
    if not .001 <= interval <= 1 or type(strict) is not bool:
        raise ValueError("Expected a sampling period from 1 ms to 1 s and a boolean policy.")
    if type(argv) not in (tuple, list) or not argv or not all(isinstance(s, (str, os.PathLike)) for s in argv):
        raise TypeError("Expected a nonempty argument list.")
    if any(f is not None and not callable(getattr(f, "fileno", None)) for f in (stdout, stderr)):
        raise TypeError("Redirect output to open files or leave it disabled.")
    if getattr(ctx._io, "admission", None) is None:
        raise RuntimeError("External execution needs a live resource grant.")
    width = ctx.slots if threads is None else threads
    with ctx.reserve_threads(width), platform_resources.worker_tree(None, ctx) as (attach, group):
        child_env = _environment(env, width)
        ctx.checkpoint()
        # On Windows assign the suspended child to its job before any user code runs.
        options = dict(creationflags=4) if attach is not None else dict(process_group=group)
        with subprocess.Popen(tuple(argv), env=child_env, cwd=cwd, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL if stdout is None else stdout,
                              stderr=subprocess.DEVNULL if stderr is None else stderr, **options) as child:
            probe = _ThreadProbe(ctx, width)
            try:
                if attach is not None:
                    from ..platform_resources._windows import resume_worker
                    attach(int(child._handle))
                    resume_worker(child.pid)
                while child.poll() is None:
                    ctx.checkpoint()
                    if probe.sample(child.pid) and strict:
                        raise NativeThreadLimit(probe.report())
                    remaining = ctx.remaining
                    try:
                        child.wait(timeout=interval if remaining is None else min(interval, remaining))
                    except subprocess.TimeoutExpired:
                        pass
                ctx.checkpoint()
                report = probe.report()
                if child.returncode:
                    raise ExternalProcessError(child.returncode, report)
                return report
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
                probe.finish()
