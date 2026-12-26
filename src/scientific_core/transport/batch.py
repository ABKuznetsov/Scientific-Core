"""Experimental host-side orchestration of independent, scoped downloads."""
from dataclasses import dataclass
from http.client import HTTPException
from sqlite3 import Error as SQLiteError

from ..sdk.activation import register_downloads
from . import DataRef
from .disk import TemporaryDiskQuotaExceeded, _checkpoint
from .limits import TransferBudget, TransferLimitExceeded, TransferUsage


@dataclass(frozen=True, slots=True)
class TransferItemResult:
    resource: str
    status: str
    ref: DataRef | None = None
    error_type: str | None = None
    limit_reason: str | None = None


class TransferBatch:
    """Bind the host manifest and destination to one application's scoped clients."""

    def __init__(self, manager, sources, destination, staging, *, max_items, max_bytes, policy=None,
                 budget=None, branch="network-transport", chunk_size=1024 * 1024):
        if type(max_items) is not int or max_items < 1 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Expected a positive item limit and nonnegative byte limit.")
        sources = {key: (url, ref) for key, (url, ref) in sources.items()}
        if any(type(key) is not str or type(ref) is not DataRef for key, (_, ref) in sources.items()):
            raise TypeError("Expected host resource names and DataRef values.")
        self._refs = {key: ref for key, (_, ref) in sources.items()}
        self._manager = manager
        self._max_items = max_items
        self._max_bytes = max_bytes
        self._branch = branch
        register_downloads(manager, sources, destination, staging, policy=policy,
                           budget=budget, branch=branch, chunk_size=chunk_size)

    def transfer(self, actor, resources):
        """Trusted host supplies actor identity. Validate the whole manifest before I/O."""
        if type(resources) is not tuple or len(resources) > self._max_items:
            raise ValueError("Expected a bounded tuple of resource names.")
        unique_refs = {self._refs[name] for name in resources}
        if sum(ref.size for ref in unique_refs) > self._max_bytes:
            raise ValueError("Transfer exceeds the manifest content budget.")
        client = self._manager.client(actor)
        results = []
        for name in resources:
            _checkpoint()
            try:
                ref = client.call(self._branch, "download", name)
            except (TransferLimitExceeded, TemporaryDiskQuotaExceeded) as error:
                reason = error.resource
                if isinstance(error, TemporaryDiskQuotaExceeded):
                    reason = "disk_" + reason
                results.append(TransferItemResult(name, "limited", error_type=type(error).__name__,
                                                  limit_reason=reason))
            except PermissionError:
                results.append(TransferItemResult(name, "denied"))
            except (OSError, ValueError, HTTPException, SQLiteError) as error:
                _checkpoint()
                results.append(TransferItemResult(name, "failed", error_type=type(error).__name__))
            else:
                results.append(TransferItemResult(name, "ready", ref))
        return tuple(results)
