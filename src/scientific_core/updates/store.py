"""Trusted local store. Each installation owns one atomic state document."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import monotonic, time

from ..identity.keys import _check_identifier
from .. import platform_storage
from ..persistence.storage import write_atomic
from ..resources import Resources
from ..transport import DataRef, FileResolver
from .delivery import deliver
from .planning import (Generation, SignedCatalog, UpdateConflict, UpdatePlan, UpdatePlanner,
                       _artifact, _encode, _version)
from .activation import Activation, ReconciliationRequired


class UpdateTrustError(PermissionError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class Discovery:
    status: str
    signed: SignedCatalog | None = None
    releases: tuple = ()


def _generation(row):
    return Generation(row["installation"], row["generation"], tuple(map(_artifact, row["artifacts"])))


@contextmanager
def _lock(path, *, shared=False):
    from contextlib import ExitStack
    with ExitStack() as stack:
        try:
            stack.enter_context(platform_storage.file_lock(path, shared=shared))
        except BlockingIOError as error:
            raise UpdateConflict("busy") from error
        yield


class UpdateStore(Activation):
    """The host owns the protected directory, signature verifier and clock."""
    def __init__(self, root, policy, *, verify=None, clock=time):
        if not platform_storage.capabilities().locking:
            raise NotImplementedError("Local update locking unavailable.")
        if not callable(clock) or (verify is not None and not callable(verify)):
            raise TypeError("Invalid clock or verifier.")
        self.planner = UpdatePlanner(policy)
        self._verify, self._clock = verify, clock
        self.root = Path(root).resolve()
        self._states = self.root / "installations"
        self._states.mkdir(parents=True, exist_ok=True)
        self._files = FileResolver(self.root / "artifacts")
        platform_storage.sync_directory(self.root)

    def _path(self, name):
        _check_identifier(name, "Installation")
        return self._states / (sha256(name.encode()).hexdigest() + ".json")

    @contextmanager
    def _owner(self, name):
        with _lock(self.root / "collection.lock", shared=True), _lock(self._path(name).with_suffix(".lock")):
            yield

    def _read(self, path):
        raw = path.read_bytes()
        doc = json.loads(raw)
        state = doc["state"]
        if (state["format"] != 1 or self._path(state["name"]) != path or
                sha256(_encode(state)).hexdigest() != doc["sha256"] or raw != _encode(doc)):
            raise ValueError("Invalid installation record.")
        return state

    def _load(self, name):
        try:
            state = self._read(self._path(name))
        except FileNotFoundError:
            return dict(format=1, name=name, channel=self.planner.policy.channel, serial=0, digest=None,
                        current=asdict(Generation(name)), previous=None, pending=None, last=None)
        if state["channel"] != self.planner.policy.channel:
            raise UpdateConflict("channel")
        return state

    def _save(self, state):
        doc = {"state": state, "sha256": sha256(_encode(state)).hexdigest()}
        write_atomic(self._path(state["name"]), _encode(doc), sync_directory=True)

    def _trust(self, state, signed):
        if type(signed) is not SignedCatalog or self._verify is None:
            raise UpdateTrustError("verifier_required")
        catalog = signed.catalog
        raw = catalog.encode()
        if catalog.channel != state["channel"]:
            raise UpdateTrustError("channel")
        try:
            valid = self._verify(signed.key_id, raw, signed.signature)
        except Exception as error:
            raise UpdateTrustError("verification_failed") from error
        if valid is not True:
            raise UpdateTrustError("untrusted")
        now = self._clock()
        if type(now) not in (int, float) or not isfinite(now) or now < 0 or now >= catalog.expires:
            raise UpdateTrustError("expired")
        digest = sha256(raw).hexdigest()
        if catalog.serial < state["serial"] or (catalog.serial == state["serial"] and state["digest"] != digest):
            raise UpdateTrustError("rollback_or_mix")
        if catalog.serial > state["serial"]:
            state.update(serial=catalog.serial, digest=digest)
            self._save(state)

    @staticmethod
    def _current(state):
        if state["pending"]:
            raise ReconciliationRequired(state["pending"]["id"])
        return _generation(state["current"])

    def current(self, name):
        return self._current(self._load(name))

    def discover(self, name, source, *, elapsed, endpoint=None):
        """One host-triggered poll. No scheduler thread. The source must honor its deadline."""
        policy = self.planner.policy
        if type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid elapsed time.")
        if elapsed < policy.delay:
            return Discovery("deferred")
        if endpoint is not None:
            if policy.egress is None:
                return Discovery("offline")
            policy.egress.require(endpoint)
        started = monotonic()
        try:
            signed = source(endpoint, policy.timeout)
        except TimeoutError:
            return Discovery("timeout")
        except OSError:
            return Discovery("unavailable")
        if monotonic() - started > policy.timeout:
            return Discovery("timeout")
        with self._owner(name):
            state = self._load(name)
            current = self._current(state)
            try:
                self._trust(state, signed)
            except UpdateTrustError as error:
                if error.reason == "expired":
                    return Discovery("expired")
                raise
            old = {a.name: _version(a.release.version) for a in current.artifacts}
            items = tuple(a.release for a in self.planner.available(signed.catalog)
                          if a.name not in old or _version(a.release.version) > old[a.name])
            return Discovery("available" if items else "unchanged", signed, items)

    def plan(self, name, signed, roots, *, disable=()):
        with self._owner(name):
            state = self._load(name)
            current = self._current(state)
            self._trust(state, signed)
            return self.planner.plan(current, signed.catalog, roots, disable=disable)

    def _validate(self, state, plan, signed):
        current = self._current(state)
        if type(plan) is not UpdatePlan or current != plan.current:
            raise UpdateConflict("stale_generation")
        self._trust(state, signed)
        if plan != self.planner.plan(current, signed.catalog, plan.roots, disable=plan.disable):
            raise UpdateTrustError("plan_mismatch")

    def _check_files(self, generation):
        for item in generation.artifacts:
            self._files.verify(item.ref)

    def stage(self, plan, signed, resources, *, bundle=None, urls=None, parallel=1, buffer=65536,
              progress=None, cancelled=None):
        """Verify and cache artifacts. Never publish a partial selection."""
        name = plan.current.installation
        with self._owner(name):
            state = self._load(name)
            self._validate(state, plan, signed)
            results = deliver(self.root, self._files, self.planner.policy, plan, resources,
                              bundle=bundle, urls=urls, parallel=parallel, buffer=buffer,
                              progress=progress, cancelled=cancelled)
            for item in plan.target:
                resources.run(lambda ctx: self._files.verify(item.ref),
                              request=Resources(1, min(buffer, resources.limits.memory_bytes, item.size + 1)),
                              cancelled=cancelled)
            self._trust(state, signed)
            return results

    @contextmanager
    def open(self, name):
        """Hold a generation across collection, including after another activation."""
        with _lock(self.root / "collection.lock", shared=True):
            generation = self.current(name)
            self._check_files(generation)
            yield generation

    def path(self, item):
        """Host adapter path. Keep the generation open for the entire use."""
        self._files.verify(item.ref)
        return self._files.directory / item.release.digest.sha256

    def forget_previous(self, name, generation):
        with self._owner(name):
            state = self._load(name)
            self._current(state)
            if not state["previous"] or state["previous"]["generation"] != generation:
                raise UpdateConflict("rollback_generation")
            state["previous"] = None
            self._save(state)

    def remove(self, ref):
        if type(ref) is not DataRef:
            raise TypeError("Expected DataRef.")
        with _lock(self.root / "collection.lock"):
            for path in self._states.glob("*.json"):
                state = self._read(path)
                records = [state["current"], state["previous"]]
                if state["pending"]:
                    records.append(state["pending"]["target"])
                for record in records:
                    if record and any(a.ref.fingerprint == ref.fingerprint for a in _generation(record).artifacts):
                        raise UpdateConflict("in_use")
            self._files.verify(ref)
            (self._files.directory / ref.fingerprint.sha256).unlink()
            platform_storage.sync_directory(self._files.directory)
