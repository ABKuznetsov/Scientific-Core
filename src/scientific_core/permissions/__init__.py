"""Host-managed exact grants for a release, action and resource."""

from contextlib import contextmanager
from math import isfinite
from secrets import token_hex
from threading import RLock, local
from time import monotonic

from ..release import Release
from .audit import AccessAudit


class Permissions:
    def __init__(self, *, audit=None):
        self._grants = {}
        self._lock = RLock()
        self._checks = local()
        self._audit = AccessAudit() if audit is None else audit
        self._closed = False

    def grant(self, release: Release, action: str, resource, *, ttl=None):
        if type(release) is not Release or type(action) is not str or not action:
            raise TypeError("Expected a release and action.")
        if ttl is not None and (type(ttl) not in (int, float) or not isfinite(ttl) or ttl <= 0):
            raise ValueError("Expected a finite positive lifetime in seconds.")
        key = (release, action, resource)
        with self._lock:
            if self._closed:
                raise PermissionError("Permissions are closed.")
            previous = self._grants.get(key)
            if previous is not None:
                self._audit._record("release.replaced", previous[0])
            ticket = token_hex(16)
            self._grants[key] = (ticket, None if ttl is None else monotonic() + ttl)
            # A later recipient can renew a shared, still-live grant in this
            # same group check. A revocation or another writer breaks continuity.
            current = getattr(self._checks, "current", None)
            if current is not None and current[1] and previous is not None:
                required = current[0]
                old, expiry = previous
                if required.get(key) == old and (expiry is None or monotonic() < expiry):
                    required[key] = ticket
            self._audit._record("release.granted", ticket)
            return ticket

    def revoke(self, release: Release, action: str, resource):
        with self._lock:
            grant = self._grants.pop((release, action, resource), None)
            if grant:
                self._audit._record("release.revoked", grant[0])

    def revoke_release(self, release: Release):
        """Withdraw every grant for this exact release, leaving other versions alone."""
        with self._lock:
            keys = [key for key in self._grants if key[0] == release]
            for key in keys:
                self.revoke(*key)
            return len(keys)

    def _stop(self):
        with self._lock:
            self._closed = True
            for key in tuple(self._grants):
                self.revoke(*key)

    def _require_method(self, release, contract, inputs):
        """Execution and resumption use the same release-scoped rights."""
        with self._lock:
            self.require(release, "execute", contract)
            for binding in inputs:
                self.require(release, "read", binding.ref)

    def _capture(self, required, check, *args, group=False):
        outer = getattr(self._checks, "current", None)
        self._checks.current = required, group
        try:
            return check(*args)
        finally:
            self._checks.current = outer

    def _pin(self, check):
        """Bind all passes of one operation to the first ticket for each required right."""
        required = {}

        def pinned(*args):
            result = self._capture(required, check, *args)
            with self._lock:
                # require() also records these tickets in any enclosing publication.
                self._recheck(required)
            return result

        return pinned

    def _recheck(self, required):
        for key, ticket in required.items():
            self.require(*key)
            if self._grants[key][0] != ticket:
                raise PermissionError("Release grant changed during publication.")

    @contextmanager
    def _publication(self, check, *, group=False):
        """Run owner predicates unlocked, then hold their grants through publication."""
        required = {}
        self._capture(required, check, group=group)
        with self._lock:
            self._recheck(required)
            yield lambda: self._recheck(required)

    def require(self, release: Release, action: str, resource):
        key = (release, action, resource)
        with self._lock:
            grant = self._grants.get(key)
            if grant is not None:
                ticket, expiry = grant
                if expiry is None or monotonic() < expiry:
                    current = getattr(self._checks, "current", None)
                    if current is not None:
                        current[0].setdefault(key, ticket)
                    return
                del self._grants[key]
                self._audit._record("release.expired", ticket)
            raise PermissionError("Missing or expired release permission.")
