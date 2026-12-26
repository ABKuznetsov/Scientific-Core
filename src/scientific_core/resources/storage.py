"""Cooperative admission for atomic writes within one dedicated local tree."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from os import scandir
from pathlib import Path
from shutil import disk_usage
from threading import Condition, RLock
from weakref import WeakSet


class StorageQuotaExceeded(RuntimeError):
    def __init__(self, requested, available):
        self.requested, self.available = requested, available
        super().__init__(f"Persistent storage requires {requested} bytes, available {available}.")


@dataclass(frozen=True, slots=True)
class StorageUsage:
    limit: int
    stored: int
    denied: int
    reserved: int = 0
    volume_free: int | None = None
    min_free_bytes: int = 0

    @property
    def available(self):
        remaining = self.limit - self.stored
        if self.volume_free is not None:
            remaining = min(remaining, self.volume_free-self.min_free_bytes)
        return max(0, remaining-self.reserved)


class PersistentStorageBudget:
    """One trusted host shares this instance across all writers to a dedicated directory."""
    def __init__(self, directory, limit, *, min_free_bytes=0):
        if any(type(n) is not int or n < 0 for n in (limit, min_free_bytes)):
            raise ValueError("Expected a nonnegative byte limit.")
        self._root = Path(directory).resolve(strict=True)
        if not self._root.is_dir():
            raise NotADirectoryError(directory)
        self._limit = limit
        self._floor = min_free_bytes
        self._lock = RLock()
        self._idle = Condition(self._lock)
        self._active = 0
        self._dirty = False
        self._denied = 0
        self._reserved = 0
        self._stored = None
        self._disposable = WeakSet()

    def _space(self, size):
        """Under the admission lock, reclaim optional copies before rejecting a durable write."""
        available = self.usage().available
        if size > available:
            for cache in tuple(self._disposable):
                try:
                    cache._trim(0)
                except OSError:
                    continue
                available = self.usage().available
                if size <= available:
                    break
        return available

    def _snapshot(self, credit=0):
        free = disk_usage(self._root).free if self._floor else None
        return StorageUsage(self._limit, self._stored, self._denied, self._reserved-credit,
                            free, self._floor)

    def usage(self):
        """Report committed lengths and reservations, including in-flight staging."""
        with self._lock:
            if self._active:
                # Scanning a partial write would charge the same bytes twice.
                return self._snapshot()
            folders, total = [self._root], 0
            while folders:
                with scandir(folders.pop()) as entries:
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            folders.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        else:
                            raise ValueError("Storage budget requires a private tree of regular files.")
            self._stored = total
            self._dirty = False
            return self._snapshot()

    def _check_root(self, directory):
        if not Path(directory).resolve().is_relative_to(self._root):
            raise ValueError("Write outside the managed storage root.")

    def _claim(self, directory, size):
        """One long-lived writer. Charge only actual growth against its headroom."""
        self._check_root(directory)
        with self._lock:
            self._idle.wait_for(lambda: not self._active)
            available = self._space(size)
            if size > available:
                self._denied += 1
                raise StorageQuotaExceeded(size, available)
            self._reserved += size
            return _Claim(self, size)

    def _rewrite(self, peak):
        # A background copy has no claim on the producer's protected space.
        return _Claim(self, 0).admit(peak, 0)

    @contextmanager
    def _reserve(self, directory, size, *, disposable=False):
        # Serialize admission through replacement. No scan can see a sibling's
        # partial write, and a failed replacement is accounted by the next scan.
        with self._lock:
            self._check_root(directory)
            self._idle.wait_for(lambda: not self._active)
            available = self.usage().available if disposable else self._space(size)
            if size > available:
                self._denied += 1
                raise StorageQuotaExceeded(size, available)
            try:
                yield
            finally:
                # Generic writers can replace or remove files of unknown size.
                self._stored = None


@dataclass(slots=True)
class _Delta:
    growth: int


class _Claim:
    def __init__(self, budget, size):
        self.budget = budget
        self.remaining = size

    @contextmanager
    def admit(self, peak, growth):
        """Include staged bytes at admission, reconcile replaced bytes after publication."""
        change = _Delta(growth)
        budget = self.budget
        with budget._lock:
            if budget._dirty:
                budget._idle.wait_for(lambda: not budget._active)
            if budget._stored is None or budget._dirty:
                budget.usage()
            available = budget._snapshot(self.remaining).available
            if peak > available:
                budget._denied += 1
                raise StorageQuotaExceeded(peak, available)
            extra = max(0, peak-self.remaining)
            budget._reserved += extra
            budget._active += 1
        # Each recorder owns its directory. Concurrent syncs need no global
        # mutex once the peak including the staged replacement is charged.
        success = False
        try:
            yield change
            success = True
        finally:
            with budget._lock:
                budget._reserved -= extra
                if success:
                    budget._stored += change.growth
                    used = min(self.remaining, max(0, change.growth))
                    self.remaining -= used
                    budget._reserved -= used
                else:
                    budget._dirty = True
                budget._active -= 1
                if not budget._active:
                    budget._idle.notify_all()

    def close(self):
        with self.budget._lock:
            self.budget._reserved -= self.remaining
            self.remaining = 0


def _admit(budget, directory, size):
    if budget is None:
        return nullcontext()
    if type(budget) is not PersistentStorageBudget:
        raise TypeError("Expected a persistent storage budget.")
    return budget._reserve(directory, size)
