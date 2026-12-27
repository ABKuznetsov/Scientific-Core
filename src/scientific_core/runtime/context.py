"""Invocation-scoped cooperative controls for trusted local methods."""

from contextlib import contextmanager
from contextvars import Context, ContextVar
from concurrent.futures import CancelledError, Future, wait
from math import isfinite
from time import monotonic
from threading import Event, Lock, get_ident

from ..revisions import Snapshot
from ..transport.memory import _allocation
from ..transport.disk import _task_io
from .diagnostics import _current

_active = ContextVar("scientific_execution", default=None)


class ExecutionTimeout(TimeoutError):
    """The cooperative execution deadline expired, independently of any I/O."""


class ExecutionContext:
    def __init__(self, *, cancelled=None, timeout=None, progress=None, diagnostic=None, partial=None, parent=None, slots=None):
        if timeout is not None and (not isfinite(timeout) or timeout < 0):
            raise ValueError("Expected a finite nonnegative timeout.")
        if slots is None:
            slots = parent.slots if parent is not None else 1
        if type(slots) is not int or slots < 1 or (parent is not None and slots > parent.slots):
            raise ValueError("Slot request exceeds the available budget or is invalid.")
        self._slots = slots
        self._threads = 0
        self._thread_lock = Lock() if parent is None else parent._thread_lock
        self._io = _task_io.get() if parent is None else parent._io
        if parent is None and self._io is not None and getattr(self._io, "admission", None) is not None:
            if self._io.root is None:
                self._io.root = self
        self._memory = _allocation.get() if parent is None else parent._memory
        self._deadline = None if timeout is None else monotonic() + timeout
        self._cancelled = cancelled
        self._progress = progress
        self._diagnostic = diagnostic
        self._partial = partial
        self._messages = []
        self._parent = parent
        self._state_channel = None
        self._last_progress = 0.0

    @property
    def slots(self):
        return self._slots

    def recommended_slots(self):
        """Cached suggestion for the next cooperative block. The original grant is retained."""
        self.checkpoint()
        job = self._io
        if job is None or job.host.machine is None:
            return self.slots
        width = job.host.machine._recommended_slots(job.resources.slots, job.workload == "interactive")
        return min(self.slots, width)

    def _can_wait(self):
        job = self._io
        return (_active.get() is self and self._parent is None and job is not None
                and getattr(job, "root", None) is self and job.thread == get_ident()
                and job.admission.cpu_state == "running")

    def wait_for(self, signal, timeout=None, *, min_slots=None):
        """Lend CPU until an Event or Future is ready. Return False on a signal timeout after re-admission."""
        job = self._io
        if not self._can_wait():
            raise RuntimeError("Only a running root invocation can lend its CPU grant.")
        if timeout is not None and (type(timeout) not in (int, float) or not isfinite(timeout) or timeout < 0):
            raise ValueError("Expected a finite nonnegative signal timeout.")
        if min_slots is not None and (type(min_slots) is not int or not 1 <= min_slots <= self.slots):
            raise ValueError("Invalid minimum continuation width.")
        if isinstance(signal, Event):
            ready, block = signal.is_set, signal.wait
        elif isinstance(signal, Future):
            ready = signal.done
            def block(duration):
                return bool(wait((signal,), timeout=duration).done)
        else:
            raise TypeError("Expected a threading.Event or concurrent.futures.Future.")
        self.checkpoint()
        with self._thread_lock:
            if self._threads:
                raise RuntimeError("Finish the native thread reservation before waiting.")
        if ready():
            return True
        if timeout == 0:
            return False
        until = None if timeout is None else monotonic() + timeout

        def wait_signal():
            while True:
                self.checkpoint()
                if ready():
                    return True
                delay = .025 if until is None else min(.025, until - monotonic())
                if delay <= 0:
                    return False
                if block(delay):
                    return True

        target = self.slots if min_slots is None else job.admission.granted.slots
        signalled, grant = job.admission.wait(wait_signal, target, min_slots or self.slots, self.checkpoint)
        self._slots = grant.slots
        job.resources = grant
        self.checkpoint()
        return signalled

    @property
    def state_schema(self):
        """The versioned method state requested by the host, or None when disabled."""
        return None if self._state_channel is None else self._state_channel.schema

    @property
    def initial_state(self):
        """Approved immutable starting snapshot for this direct invocation, or None."""
        self.checkpoint()
        return None if self._state_channel is None else self._state_channel.initial

    def save_state(self, snapshot):
        """Wait for the owner to durably acknowledge a private method checkpoint."""
        if _active.get() is not self or self._state_channel is None:
            raise RuntimeError("No workflow state channel for this invocation.")
        if type(snapshot) is not Snapshot or not snapshot.payload:
            raise TypeError("Expected a nonempty immutable state snapshot.")
        with self.reserve_memory(len(snapshot.payload)):
            self._state_channel.save(self, snapshot)

    @property
    def resources(self):
        """Composite task grant. A child may have a narrower slot limit."""
        return self._io.resources if self._io is not None else None

    @property
    def implementation(self):
        return self._io.selected if self._io is not None else None

    @contextmanager
    def reserve_threads(self, count):
        """Claim a library's total parallel width, including its calling thread."""
        if _active.get() is not self:
            raise RuntimeError("An active task is required.")
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive thread count.")
        self.checkpoint()
        path, node = [], self
        while node is not None:
            path.append(node)
            node = node._parent
        with self._thread_lock:
            if any(ctx._threads + count > ctx.slots for ctx in path):
                raise BufferError("Thread request exceeds the available slots.")
            for ctx in path:
                ctx._threads += count
        try:
            yield count
        finally:
            with self._thread_lock:
                for ctx in path:
                    ctx._threads -= count

    @contextmanager
    def _worker_slots(self):
        """A spawned worker keeps its calling context's width until it has exited."""
        active = _active.get()
        if getattr(self._io, "admission", None) is None:
            yield
        elif active is None or active._io is not self._io:
            raise RuntimeError("Managed workers need their owning execution context.")
        else:
            with active.reserve_threads(self.slots):
                yield

    def run_external(self, argv, *, threads=None, env=None, cwd=None, stdout=None, stderr=None,
                     sample_interval=.05, strict=True):
        """Run one trusted executable within this grant. Count live threads of its direct process."""
        from .external import run_external
        return run_external(self, argv, threads, env, cwd, stdout, stderr, sample_interval, strict)

    def block_ranges(self, length, *, item_bytes, buffers=1, max_items=None):
        """Yield half-open, bounded spans using the remaining task allowance."""
        if type(length) is not int or length < 0 or any(
                type(n) is not int or n < 1 for n in (item_bytes, buffers)) or (
                max_items is not None and (type(max_items) is not int or max_items < 1)):
            raise ValueError("Invalid block dimensions.")
        start = 0
        while start < length:
            if self.memory_available is None or _active.get() is not self:
                raise RuntimeError("An active memory reservation is required.")
            self.checkpoint()
            step = min(self.memory_available // (item_bytes * buffers), max_items or length, length - start)
            if step == 0:
                raise MemoryError("A single item does not fit the active buffers.")
            yield start, start + step
            start += step

    @property
    def memory_bytes(self):
        """Shared task allowance in bytes, or None without a declared reservation."""
        return None if self._memory is None else self._memory.limit

    @property
    def memory_available(self):
        return None if self._memory is None else self._memory.available

    @contextmanager
    def reserve_memory(self, size):
        """Account for a temporary working buffer inside the running task."""
        if _active.get() is not self or self._memory is None:
            raise RuntimeError("An active task memory reservation is required.")
        self.checkpoint()
        with self._memory.reserve(size):
            yield

    @contextmanager
    def _lend_memory(self):
        """Exclude delegated capacity from host callbacks until the worker replies."""
        size = self.memory_available
        if size is None:
            yield None
        else:
            with self._memory.reserve(size):
                yield size

    def run_child(self, work, *, slots=None, timeout=None):
        """Execute a nested unit synchronously inside this invocation's reservation."""
        if _active.get() is not self:
            raise RuntimeError("Nested work requires the active execution context.")
        child = ExecutionContext(parent=self, slots=slots, timeout=timeout, diagnostic=self.warn)
        return child._run(work, child)

    def _run(self, work, *args):
        """Only the task's allowance, trace and explicit controls cross into a call."""
        trace = _current.get()

        def invoke():
            _allocation.set(self._memory)
            _task_io.set(self._io)
            _current.set(trace)
            with self.activate():
                result = work(*args)
                self.checkpoint()
                return result

        return Context().run(invoke)

    @property
    def remaining(self):
        local = None if self._deadline is None else max(0.0, self._deadline - monotonic())
        inherited = None if self._parent is None else self._parent.remaining
        if local is None or inherited is None:
            return inherited if local is None else local
        return min(local, inherited)

    def checkpoint(self):
        if self._parent is not None:
            self._parent.checkpoint()
        if self._cancelled is not None and self._cancelled():
            raise CancelledError("Execution cancelled.")
        if self.remaining == 0:
            raise ExecutionTimeout("Execution deadline exceeded.")
        if (self._io is not None and getattr(self._io, "admission", None) is not None
                and self._io.admission.cpu_state == "aborted"):
            raise RuntimeError("A failed CPU handoff cannot publish a result.")

    def report(self, fraction):
        self.checkpoint()
        if type(fraction) not in (int, float) or not self._last_progress <= fraction <= 1:
            raise ValueError("Expected progress between zero and one.")
        self._last_progress = fraction
        if self._progress is not None:
            self._progress(fraction)

    def preview(self, snapshot):
        """Report a transient immutable observation while the method is running."""
        self.checkpoint()
        if type(snapshot) is not Snapshot:
            raise TypeError("Expected an inline preview snapshot.")
        if self._partial is not None:
            self._partial(snapshot)
        elif self._parent is not None:
            self._parent.preview(snapshot)

    def warn(self, message):
        self.checkpoint()
        if type(message) is not str or not message.strip():
            raise ValueError("Expected a diagnostic message.")
        self._messages.append(message)
        if self._diagnostic is not None:
            self._diagnostic(message)

    @property
    def warnings(self):
        return tuple(self._messages)

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            self.checkpoint()
            yield
        finally:
            _active.reset(token)


def current_execution():
    context = _active.get()
    if context is None:
        raise RuntimeError("No current method invocation.")
    return context
