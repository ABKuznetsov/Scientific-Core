"""Coalesced transient work for one view. The owner polls once per frame."""
from dataclasses import dataclass
from math import isfinite

from ..lifecycle import ScopeClosed, _participating, _check_shutdown
from ..project import _prepare_only
from . import Status, TaskManager


@dataclass(frozen=True, slots=True)
class PreviewResult:
    request_id: int
    value: object
    error: str | None
    final: bool = True


class LatestPreview:
    """One running request, one replaceable pending request, no durable history."""

    def __init__(self, *, memory_budget=None, resource_group=None, result_size=None):
        width = 1 if resource_group is None else resource_group.limits.slots
        self._manager = TaskManager(max_active=width, memory_budget=memory_budget,
                                    max_outstanding=1, resource_group=resource_group, result_size=result_size)
        self._budget = memory_budget if resource_group is None else resource_group._host.memory
        self._group = resource_group
        self._lifetime = None
        self._sequence = 0
        self._latest = None
        self._pending = self._active = None
        self._closed = False

    def _open(self):
        if self._closed:
            raise ScopeClosed("Preview queue is closed.")

    @property
    def busy(self):
        return self._active is not None or self._pending is not None

    @property
    def closed(self):
        return self._closed

    @property
    def waiting(self):
        """The latest request has not entered a worker yet, possibly pending admission."""
        return self._pending is not None or (self._active is not None and
                self._manager.get(str(self._active[0])).status is Status.PENDING)

    def request(self, work, *, refine=None, current=None, memory_bytes=0, timeout=None, max_slots=1):
        """Supersede previous work. The next poll starts the most recent request."""
        self._open()
        if not callable(work) or any(v is not None and not callable(v) for v in (current, refine)):
            raise TypeError("Expected work(context) and an optional current() predicate.")
        if (type(memory_bytes) is not int or memory_bytes < 0 or
                (memory_bytes and (self._budget is None or memory_bytes > self._budget.limit)) or
                (self._group is not None and memory_bytes > self._group.limits.memory_bytes)):
            raise ValueError("Invalid preview memory allowance.")
        if timeout is not None and (not isfinite(timeout) or timeout < 0):
            raise ValueError("Invalid preview timeout.")
        if type(max_slots) is not int or not 1 <= max_slots <= self._manager.max_active:
            raise ValueError("Invalid preview CPU width.")
        self.cancel()
        self._sequence += 1
        self._latest = self._sequence
        self._pending = self._sequence, work, current, memory_bytes, timeout, refine, max_slots
        return self._sequence

    def cancel(self):
        self._latest = None
        self._pending = None
        if self._active is not None:
            task_id = str(self._active[0])
            if self._manager.get(task_id).status in (Status.RUNNING, Status.PENDING):
                self._manager.cancel(task_id)
            else:
                self._manager.discard_result(task_id)

    def poll(self):
        """Never wait for a worker. Yield each current result or failure at most once."""
        return self._poll()

    def _poll(self, owner=None):
        self._open()
        manager = self._manager
        manager.poll()
        if self._active is not None:
            number, current, refinement = self._active
            task_id = str(number)
            task = manager.get(task_id)
            if task.status in (Status.PENDING, Status.RUNNING, Status.CANCELLING):
                return None
            self._active = None
            value = manager._retire_preview(task_id, owner if number == self._latest else None)
            if task.status is not Status.CANCELLED and number == self._latest:
                if current is not None and not current():
                    return None
                if number != self._latest or self._closed:
                    return None
                if task.status is Status.FAILED:
                    return PreviewResult(number, None, task.error)
                self._pending = refinement
                return PreviewResult(number, value, None, final=refinement is None)
        if self._pending is not None:
            number, work, current, memory_bytes, timeout, refine, width = self._pending
            self._pending = None
            if (current is not None and not current()) or number != self._latest or self._closed:
                return None

            def execute(ctx):
                with _participating(self), _prepare_only():
                    return work(ctx)

            manager.submit(str(number), execute, memory_bytes=memory_bytes, timeout=timeout,
                           slots=width, min_slots=1 if width > 1 else None,
                           workload="interactive" if self._group is not None else "foreground")
            refinement = None if refine is None else (number, refine, current, memory_bytes, timeout, None, width)
            self._active = number, current, refinement
        return None

    def stop(self):
        self._closed = True
        self._latest = None
        self._pending = None
        self._manager.stop()

    def close(self):
        _check_shutdown((id(self),))
        if self._lifetime is not None and not self._lifetime.closed:
            return self._lifetime.close()
        self.stop()
        self._manager.close()
        if self._active is not None:
            self._manager._retire_preview(str(self._active[0]))
            self._active = None
