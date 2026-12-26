"""Explicit activation of host-supplied local method adapters."""

from dataclasses import asdict, dataclass
from types import ModuleType
from collections.abc import Callable

from ..registry import Capability, CapabilityRegistry
from ..identity import RevisionRef
from ..release import Release
from .package import SDK_API, _read_package


@dataclass(frozen=True, slots=True)
class Extension:
    release: Release
    methods: tuple[tuple[Capability, Callable], ...]
    requires: tuple[Release, ...] = ()
    package: bytes | None = None


@dataclass(frozen=True, slots=True)
class Selection:
    capability: Capability
    release: Release


@dataclass(frozen=True, slots=True)
class Candidate:
    """Local registration and grant evidence, never authority to run."""
    selection: Selection
    releases: tuple[Release, ...]
    missing_rules: tuple[str, ...]
    execution_allowed: bool
    unreadable: tuple[RevisionRef, ...]

    @property
    def ready(self):
        return self.execution_allowed and not self.unreadable and not self.missing_rules


class PluginHost:
    def __init__(self, contracts, permissions):
        self.contracts = contracts
        self.permissions = permissions
        self._installed = {}
        self._registry = CapabilityRegistry(contracts)
        self._methods = {}
        self._first_release = {}

    def _publish(self, installed, before_publish=None):
        from graphlib import TopologicalSorter
        registry = CapabilityRegistry(self.contracts)
        methods = {}
        pins = {key: ext.release for key, ext in installed.items()}
        for extension in installed.values():
            if any(pins.get(dep.provider_id) != dep for dep in extension.requires):
                raise ValueError("Missing or incompatible provider dependency.")
            if type(extension.methods) is not tuple:
                raise TypeError("Expected immutable method declarations.")
            for entry in extension.methods:
                if type(entry) is not tuple:
                    raise TypeError("Expected a capability and handler pair.")
                capability, handler = entry
                if capability.provider_id != extension.release.provider_id or not callable(handler):
                    raise ValueError("Invalid method adapter.")
                if capability in methods:
                    raise ValueError("Duplicate method adapter.")
                registry.register(capability)
                methods[capability] = (extension.release, handler)
        # Direct trusted adapters and packaged adapters obey the same dependency rules.
        tuple(TopologicalSorter({key: tuple(dep.provider_id for dep in ext.requires)
                                 for key, ext in installed.items()}).static_order())
        with self.permissions._lock:
            if before_publish is not None:
                before_publish()
            for cap, (release, _) in methods.items():
                self._first_release.setdefault(cap, release)
            self._installed, self._methods, self._registry = installed, methods, registry

    def install(self, extension: Extension, artifact: bytes):
        extension.release.verify(artifact)
        installed = self._installed.copy()
        installed[extension.release.provider_id] = extension
        self._publish(installed)

    def load_source(self, release: Release, source: bytes):
        """Activate explicitly trusted single-module Python plugins in this process."""
        release.verify(source)
        self.permissions.require(release, "activate", release.provider_id)
        extension = self._load_module(release, source)
        with self.permissions._lock:
            self.permissions.require(release, "activate", release.provider_id)
            self.install(extension, source)

    @staticmethod
    def _load_module(release, source, requires=(), package=None):
        module = ModuleType(release.provider_id)
        code = compile(source, f"<{release.provider_id}@{release.version}>", "exec")
        exec(code, module.__dict__)
        return Extension(release, tuple(module.methods()), requires, package)

    def load_package(self, expected: Release, artifact: bytes):
        """Check pinned bytes and exact dependencies before executing trusted code."""
        self.activate_packages(((expected, artifact),))

    def active_releases(self):
        return tuple(self._installed[key].release for key in sorted(self._installed))

    def _dependency_releases(self, selection):
        """Only exact releases reachable from this provider, in stable order."""
        pending = [selection.release]
        found = {}
        while pending:
            release = pending.pop()
            if release.provider_id not in found:
                extension = self._installed[release.provider_id]
                if extension.release != release:
                    raise ValueError("Selected dependency is no longer installed.")
                found[release.provider_id] = release
                pending.extend(extension.requires)
        return tuple(found[key] for key in sorted(found))

    def activate_packages(self, packages):
        """Preflight a batch, load dependencies first and publish one catalog."""
        self._activate_packages(packages)

    def _activate_packages(self, packages, before_publish=None):
        candidates = {}
        for expected, artifact in packages:
            expected.verify(artifact)
            manifest, release, source = _read_package(artifact)
            if expected != release or release.provider_id in candidates:
                raise ValueError("Conflicting package selection.")
            if manifest.sdk_api != SDK_API:
                raise ValueError("Incompatible package SDK API.")
            for ref in manifest.contracts:
                self.contracts.get(ref.operation_id, ref.version)
            self.permissions.require(release, "activate", release.provider_id)
            candidates[release.provider_id] = (manifest, release, source, artifact)
        pins = {r.provider_id: r for r in self.active_releases()}
        pins.update({key: release for key, (_, release, _, _) in candidates.items()})
        dependencies = {key: ext.requires for key, ext in self._installed.items()}
        dependencies.update({key: manifest.requires for key, (manifest, _, _, _) in candidates.items()})
        from graphlib import TopologicalSorter
        graph = TopologicalSorter()
        for key, deps in dependencies.items():
            if any(pins.get(dep.provider_id) != dep for dep in deps):
                raise ValueError("Missing or incompatible provider dependency.")
            graph.add(key, *(dep.provider_id for dep in deps))
        installed = self._installed.copy()
        for key in tuple(graph.static_order()):
            if key not in candidates:
                continue
            manifest, release, source, artifact = candidates[key]
            if key in installed and installed[key].release == release and installed[key].requires == manifest.requires:
                continue
            self.permissions.require(release, "activate", release.provider_id)
            extension = self._load_module(release, source, manifest.requires, artifact)
            if {cap.contract for cap, _ in extension.methods} != set(manifest.contracts):
                raise ValueError("Exported contracts do not match the package manifest.")
            installed[key] = extension
        def verify_activation():
            for _, release, _, _ in candidates.values():
                self.permissions.require(release, "activate", release.provider_id)
            if before_publish:
                before_publish()
        self._publish(installed, verify_activation)

    def remove(self, provider_id):
        installed = self._installed.copy()
        del installed[provider_id]
        self._publish(installed)

    def discover(self, contract=None, *, provider_id=None, include_extensions=False):
        return self._registry.discover(contract, provider_id=provider_id, include_extensions=include_extensions)

    def candidates(self, contract, *, provider_id=None, include_extensions=False, reads=()):
        """Inspect active releases, dependencies, rule availability and exact grants."""
        from ..identity import ContractRef
        if type(contract) is not ContractRef:
            raise TypeError("Expected a contract reference.")
        if type(reads) is not tuple or any(type(ref) is not RevisionRef for ref in reads):
            raise TypeError("Expected a tuple of revision references.")
        self.contracts.get(contract.operation_id, contract.version)
        result = []
        for cap in self.discover(contract, provider_id=provider_id, include_extensions=include_extensions):
            choice = self.select(cap)
            def allowed(action, target):
                try:
                    self.permissions.require(choice.release, action, target)
                    return True
                except PermissionError:
                    return False
            result.append(Candidate(choice, self._dependency_releases(choice),
                                    self.contracts.missing_rules(cap.contract), allowed("execute", cap.contract),
                                    tuple(ref for ref in reads if not allowed("read", ref))))
        return tuple(result)

    def catalog(self):
        return [dict(asdict(cap), release=asdict(self._methods[cap][0])) for cap in self.discover()]

    def select(self, capability):
        return Selection(capability, self._methods[capability][0])

    def bind(self, choice, inputs):
        if type(choice) is Selection:
            selection = choice
        else:
            selection = self.select(choice)
            if self._first_release[choice] != selection.release:
                raise ValueError("Release changed; explicitly select the current release.")
        capability = selection.capability
        release, handler = self._methods[capability]
        if release != selection.release:
            raise ValueError("Selected release is no longer installed.")
        self.permissions._require_method(release, capability.contract, inputs)
        return selection, handler

    def package_for(self, selection):
        extension = self._installed[selection.capability.provider_id]
        if extension.release != selection.release:
            raise ValueError("Selected release is no longer installed.")
        return extension.package

    def resolve(self, capability, inputs=()):
        return self.bind(capability, inputs)[1]
