"""One local host charge for immutable inline buffers in an append-only store."""

from contextlib import contextmanager

from ..lifecycle import ScopeClosed
from ..revisions import Snapshot


def _buffers(revisions, runs):
    for revision in revisions:
        if type(revision.snapshot) is Snapshot:
            yield revision.snapshot.payload
    for run in runs:
        for snapshot in (run.parameters, run.requested_parameters, run.prepared_parameters):
            if snapshot is not None:
                yield snapshot.payload


class HistoryMemory:
    """The application owns the store. A preview may donate its existing host charge."""

    def __init__(self, host):
        self.host = host
        self.size = 0
        # The store keeps all accepted payloads alive, including unselected branches.
        # Before publication the result can still contain distinct equal buffers.
        self._ids = set()
        self._closed = False

    def result_size(self, change):
        from . import _inline_bytes
        with self.host._lock:
            return _inline_bytes(change, held=self._ids)

    def check_request(self, size):
        # History cannot be evicted to satisfy work, even from a sibling project.
        with self.host._lock:
            if self._closed:
                raise ScopeClosed("History owner closed.")
            if size > self.host.limits.memory_bytes - self.host._history_bytes:
                raise MemoryError("Work cannot fit alongside retained project history.")

    @contextmanager
    def stage(self, revisions, runs, credit=None, *, parameters=()):
        """Reserve the canonical delta before publication. No ledger locks across I/O."""
        additions = {}
        for data in _buffers(revisions, runs):
            if data and id(data) not in self._ids:
                additions[id(data)] = len(data)
        for snapshot in parameters:
            if snapshot.payload and id(snapshot.payload) not in self._ids:
                additions[id(snapshot.payload)] = len(snapshot.payload)
        size = sum(additions.values())
        if not size:
            yield
            return
        host = self.host
        with host._lock:
            if self._closed:
                raise ScopeClosed("History owner closed.")
            moved = 0
            if credit is not None and credit.group._host is host:
                moved = min(size, credit.size)
            extra = size - moved
            with host._make_room((), extra, "history") as ready:
                if not ready:
                    raise MemoryError("Inline project history exceeds available host memory.")
                if extra and not host.memory._try_acquire(extra):
                    raise MemoryError("Insufficient shared memory for project history.")
            try:
                self._ids.update(additions)
            except BaseException:
                self._ids.difference_update(additions)
                host.memory._release(extra)
                raise
            if extra:
                host._retained += extra
                host._trim((), {}, host._used)
            if moved:
                credit.adjust(-moved)
            self.size += size
            host._history_bytes += size
        try:
            yield
        except BaseException:
            with host._lock:
                if not self._closed:
                    self._ids.difference_update(additions)
                    if moved and not credit.closed:
                        credit.adjust(moved)
                    else:
                        extra = size
                    self.size -= size
                    host._history_bytes -= size
                    host._retained -= extra
                    host.memory._release(extra)
            raise

    def close(self):
        host = self.host
        with host._lock:
            if self._closed:
                return
            self._closed = True
            host._history_bytes -= self.size
            host._retained -= self.size
            host.memory._release(self.size)
            self.size = 0
            self._ids.clear()
