"""Host-owned admission and counters shared by local HTTP range clients."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from threading import Condition
from time import monotonic

from .disk import TemporaryDiskBudget


class TransferLimitExceeded(RuntimeError):
    """No slot, byte capacity or exclusive ownership of the requested content."""

    def __init__(self, resource):
        self.resource = resource
        super().__init__(f"Transfer admission limit reached ({resource}).")


@dataclass(frozen=True, slots=True)
class TransferUsage:
    active: int
    reserved_bytes: int
    waiting: int
    peak_active: int
    peak_bytes: int
    limited: int
    wait_seconds: float
    requests: int
    received_bytes: int


class TransferBudget:
    """Bound concurrent transfers of distinct DataRefs within one host process."""

    def __init__(self, max_active, max_bytes, *, wait_timeout=0, disk_budget=None):
        if type(max_active) is not int or max_active < 1 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Expected a positive transfer count and a nonnegative byte limit.")
        if (type(wait_timeout) not in (int, float) or wait_timeout < 0
                or not isfinite(wait_timeout)):
            raise ValueError("Expected a finite nonnegative wait timeout.")
        if disk_budget is not None and not isinstance(disk_budget, TemporaryDiskBudget):
            raise TypeError("Expected TemporaryDiskBudget.")
        self._max_active = max_active
        self._max_bytes = max_bytes
        self._timeout = wait_timeout
        self._disk = disk_budget
        self._condition = Condition()
        self._active = set()
        self._held_slots = 0
        self._delegated = set()
        self._owner = None
        self._reserved = self._waiting = self._limited = 0
        self._peak_active = self._peak_bytes = 0
        self._requests = self._received = 0
        self._wait_seconds = 0.0

    @property
    def max_active(self):
        return self._max_active

    @property
    def max_bytes(self):
        return self._max_bytes

    @property
    def disk_budget(self):
        return self._disk

    def usage(self):
        with self._condition:
            return TransferUsage(len(self._active) + self._held_slots, self._reserved, self._waiting,
                                 self._peak_active, self._peak_bytes, self._limited,
                                 self._wait_seconds, self._requests, self._received)

    def _record(self, *, received=0, requests=0):
        if self._owner is not None:
            self._owner._record(received=received, requests=requests)
        with self._condition:
            self._requests += requests
            self._received += received

    def _blocked(self, ref):
        if ref.size > self.max_bytes:
            return "bytes"
        if ref in self._active or ref in self._delegated:
            return "content"
        if len(self._active) + self._held_slots >= self.max_active:
            return "active"
        if self._reserved + ref.size > self.max_bytes:
            return "bytes"
        return None

    def _adjust(self, slots, size):
        # Existing downloads and UARM grants share both counters.
        self._held_slots += slots
        self._reserved += size
        self._peak_active = max(self._peak_active, len(self._active) + self._held_slots)
        self._peak_bytes = max(self._peak_bytes, self._reserved)
        if slots < 0 or size < 0:
            self._condition.notify_all()

    @contextmanager
    def _reserve(self, ref, check):
        with self._local(ref, check):
            owner = self._owner
            if owner is None:
                yield
                return
            # Slots and bytes were already charged. DataRef exclusivity still
            # spans delegated downloads and independent clients of the host.
            with owner._condition:
                if ref in owner._active or ref in owner._delegated:
                    owner._limited += 1
                    raise TransferLimitExceeded("content")
                owner._delegated.add(ref)
            try:
                yield
            finally:
                with owner._condition:
                    owner._delegated.remove(ref)
                    owner._condition.notify_all()

    @contextmanager
    def _local(self, ref, check):
        started = None
        try:
            while True:
                # The grant and task have their own locks. Never call them under ours.
                check()
                with self._condition:
                    reason = self._blocked(ref)
                    if reason is None:
                        self._active.add(ref)
                        self._reserved += ref.size
                        self._peak_active = max(self._peak_active, len(self._active) + self._held_slots)
                        self._peak_bytes = max(self._peak_bytes, self._reserved)
                        break
                    now = monotonic()
                    left = self._timeout if started is None else self._timeout - (now - started)
                    if ref.size > self.max_bytes or left <= 0:
                        self._limited += 1
                        raise TransferLimitExceeded(reason)
                    if started is None:
                        started = now
                        self._waiting += 1
                    self._condition.wait(min(0.05, left))
        finally:
            if started is not None:
                with self._condition:
                    self._waiting -= 1
                    self._wait_seconds += monotonic() - started
        try:
            yield
        finally:
            with self._condition:
                self._active.remove(ref)
                self._reserved -= ref.size
                self._condition.notify_all()
