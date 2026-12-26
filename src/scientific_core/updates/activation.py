"""An external adapter alone can switch a platform installation. No implicit retries."""
from dataclasses import asdict, dataclass
from uuid import uuid4

from ..identity.keys import _check_identifier
from ..lifecycle import ResourceScope
from .planning import Catalog, Generation, SignedCatalog, UpdateConflict


class ReconciliationRequired(RuntimeError):
    def __init__(self, operation):
        self.operation = operation
        super().__init__(f"Unconfirmed update {operation}. Observe before proceeding.")


@dataclass(frozen=True, slots=True)
class Health:
    imports: bool
    sdk: bool
    services: bool
    project_copy: bool

    @property
    def healthy(self):
        return all(value is True for value in (self.imports, self.sdk, self.services, self.project_copy))


@dataclass(frozen=True, slots=True)
class _ProjectTrial:
    preflight: object
    verify: object
    saved_digest: object

    def __call__(self, operation, target):
        raise RuntimeError("A package trial requires a pinned project checkpoint.")


@dataclass(frozen=True, slots=True)
class Installer:
    """One trusted adapter. Omit platform callbacks for an atomic local selection."""
    name: str
    check: object
    switch: object = None
    observe: object = None
    rollback: object = None
    restart: bool = False

    def __post_init__(self):
        _check_identifier(self.name, "Installer")
        if not callable(self.check) or type(self.restart) is not bool:
            raise TypeError("Invalid installer capability.")
        if any(f is not None and not callable(f) for f in (self.switch, self.observe, self.rollback)):
            raise TypeError("Invalid platform callback.")
        if self.switch is None and (self.observe is not None or self.rollback is not None or self.restart):
            raise ValueError("A local selection has no platform callbacks.")

    @property
    def guarantees(self):
        options = ["check"]
        if type(self.check) is _ProjectTrial:
            options.append("project-packages-v1")
        if self.switch is None:
            options.extend(("local", "rollback"))
        else:
            options.append("switch")
            if self.observe is not None:
                options.append("observe")
            if self.rollback is not None:
                options.append("rollback")
            if self.restart:
                options.append("restart")
        return tuple(options)


@dataclass(frozen=True, slots=True)
class UpdateStatus:
    operation: str
    phase: str
    generation: str
    reason: str | None = None


class Activation:
    def status(self, name):
        state = self._load(name)
        record = state["pending"] or state["last"]
        if not record:
            return None
        return UpdateStatus(record["id"], record["phase"], record["generation"], record.get("reason"))

    def receipts(self, name):
        """Return at most 32 completed operations including the last legacy receipt."""
        state = self._load(name)
        history = state.get("receipts", [state["last"]] if state["last"] else [])
        return tuple(UpdateStatus(row["id"], row["phase"], row["generation"], row.get("reason"))
                     for row in history)

    def _finish(self, state, phase, reason=None):
        operation = state["pending"]
        if phase == "committed":
            state["previous"], state["current"] = state["current"], operation["target"]
        history = state.get("receipts", [state["last"]] if state["last"] else [])
        state["last"] = dict(id=operation["id"], phase=phase, generation=state["current"]["generation"],
                             reason=reason)
        state["receipts"] = (history + [state["last"]])[-32:]
        state["pending"] = None
        self._save(state)
        return UpdateStatus(operation["id"], phase, state["current"]["generation"], reason)

    def _phase(self, state, phase):
        state["pending"]["phase"] = phase
        self._save(state)

    def activate(self, plan, signed, installer, *, confirmed, lifetime, save, require_restart=False):
        """Run from a separate controller. Close live work, checkpoint and validate a trial."""
        if confirmed is not True:
            raise PermissionError("Explicit confirmation required.")
        if type(lifetime) is not ResourceScope or not callable(save) or type(installer) is not Installer:
            raise TypeError("Expected a resource scope, a save callback and an installer.")
        if ((require_restart and not installer.restart) or
                (installer.switch is not None and (installer.observe is None or installer.rollback is None))):
            raise UpdateConflict("unsupported_guarantee")
        name = plan.current.installation
        with self._owner(name):
            state = self._load(name)
            self._validate(state, plan, signed)
            if plan.current.artifacts == plan.target:
                raise UpdateConflict("unchanged")
            target = Generation(name, uuid4().hex, plan.target)
            self._check_files(plan.current)
            self._check_files(target)
            if type(installer.check) is _ProjectTrial:
                installer.check.preflight(target)
            state["pending"] = dict(id=uuid4().hex, phase="stopping", generation=target.generation,
                                    target=asdict(target), installer=installer.name, guarantees=installer.guarantees,
                                    roots=[asdict(r) for r in plan.roots], disable=plan.disable,
                                    catalog=signed.catalog.encode().decode("ascii"),
                                    key=signed.key_id, signature=signed.signature.hex())
            self._save(state)
            reason = "shutdown"
            try:
                lifetime.close()
                reason = "checkpoint"
                if save() is not True:
                    raise RuntimeError("Checkpoint not confirmed.")
                if type(installer.check) is _ProjectTrial:
                    state["pending"]["checkpoint"] = installer.check.saved_digest()
                reason = "verification"
                self._check_files(target)
                self._trust(state, signed)
            except BaseException:
                self._finish(state, "aborted", reason)
                raise
            if installer.switch is not None:
                self._phase(state, "switching")
                self._send(installer.switch, state["pending"]["id"], plan.current, target)
            else:
                self._phase(state, "checking")
            return self._reconcile(state, installer)

    @staticmethod
    def _send(callback, operation, current, target):
        try:
            callback(operation, current, target)
        except Exception as error:
            raise ReconciliationRequired(operation) from error

    @staticmethod
    def _observe(installer, operation, current, target):
        try:
            result = installer.observe(operation)
        except Exception as error:
            raise ReconciliationRequired(operation) from error
        if result not in (current.generation, target.generation):
            raise ReconciliationRequired(operation)
        return result

    def recover(self, name, installer):
        """Only observe a dispatched action. Recheck a trial or finish a confirmed rollback."""
        with self._owner(name):
            state = self._load(name)
            pending = state["pending"]
            if not pending:
                return self.status(name)
            if (type(installer) is not Installer or pending["installer"] != installer.name
                    or tuple(pending["guarantees"]) != installer.guarantees):
                raise UpdateConflict("installer")
            return self._reconcile(state, installer)

    def _reconcile(self, state, installer):
        from .store import _generation
        from .planning import _release
        pending = state["pending"]
        operation = pending["id"]
        current, target = _generation(state["current"]), _generation(pending["target"])
        if pending["phase"] == "stopping":
            return self._finish(state, "aborted", "interrupted")
        if installer.switch is not None:
            actual = self._observe(installer, operation, current, target)
            if actual == current.generation:
                return self._finish(state, "rolled_back", pending.get("reason", "previous_active"))
            if pending["phase"] == "rolling_back":
                raise ReconciliationRequired(operation)
            self._phase(state, "checking")
        signed = SignedCatalog(Catalog.decode(pending["catalog"].encode("ascii")),
                               pending["key"], bytes.fromhex(pending["signature"]))
        reason = "verification"
        try:
            self._trust(state, signed)
            plan = self.planner.plan(current, signed.catalog, tuple(map(_release, pending["roots"])),
                                     disable=tuple(pending["disable"]))
            if plan.target != target.artifacts:
                raise UpdateConflict("target")
            self._check_files(target)
            reason = "trial"
            if type(installer.check) is _ProjectTrial:
                report = installer.check.verify(operation, target, pending["checkpoint"])
            else:
                report = installer.check(operation, target)
            valid = type(report) is Health and report.healthy
            reason = "verification"
            self._check_files(target)
            self._trust(state, signed)
            if not valid:
                reason = "health"
        except Exception:
            valid = False
        if valid:
            return self._finish(state, "committed")
        if installer.switch is not None:
            self._check_files(current)
            pending["reason"] = reason
            self._phase(state, "rolling_back")
            self._send(installer.rollback, operation, current, target)
            if self._observe(installer, operation, current, target) != current.generation:
                raise ReconciliationRequired(operation)
        return self._finish(state, "rolled_back", reason)
