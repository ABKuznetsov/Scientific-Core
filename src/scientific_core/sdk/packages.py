"""An installation controller outside the lifetime of the session it replaces."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import file_digest

from ..persistence.storage import _destination
from ..plugins.package import SDK_API, inspect_package
from ..updates import Health, Installer, UpdateConflict, UpdateStore
from ..updates.activation import _ProjectTrial


class PackageUpdates:
    """Trusted local SDK packages. The host supplies grants and a repeatable health probe."""

    def __init__(self, store, configure, probe, *, installer=None, resolver=None):
        if not isinstance(store, UpdateStore) or not callable(configure) or not callable(probe):
            raise TypeError("Expected an update store, host configuration and project probe.")
        if installer is not None and type(installer) is not Installer:
            raise TypeError("Expected an Installer.")
        self.store = store
        self._configure = configure
        self._probe = probe
        self._installer = installer
        self._resolver = resolver

    def _packages(self, generation):
        """Check the exact bytes that will be passed to the trusted module loader."""
        for item in generation.artifacts:
            raw = self.store.path(item).read_bytes()
            item.release.verify(raw)
            manifest, release = inspect_package(raw)
            if (len(raw) != item.size or release != item.release or manifest.sdk_api != SDK_API
                    or manifest.sdk_api != item.sdk or set(manifest.requires) != set(item.requires)
                    or len(manifest.contracts) != len(item.contracts)
                    or set(manifest.contracts) != set(item.contracts)):
                raise UpdateConflict("package_manifest", item.name)
            yield release, raw

    def _preflight(self, generation):
        for _ in self._packages(generation):
            pass

    def _load(self, app, generation):
        releases = tuple(a.release for a in generation.artifacts)
        self._configure(app, releases)
        if app.plugins.active_releases():
            raise UpdateConflict("unexpected_providers")
        app.plugins.activate_packages(self._packages(generation))
        if set(app.plugins.active_releases()) != set(releases):
            raise UpdateConflict("provider_set")

    def _adapter(self, checkpoint, owner=None):
        from . import Application

        def verify(operation, generation, expected):
            with Application.open_checkpoint(checkpoint, resolver=self._resolver) as app:
                if app._checkpoint_versions.pop(checkpoint) != expected:
                    raise UpdateConflict("checkpoint_changed")
                self._load(app, generation)
                registry = app.plugins._registry
                healthy = self._probe(app) is True
                healthy = healthy and registry is app.plugins._registry and not app.lifecycle.closed
            report = Health(True, True, healthy, healthy)
            if healthy and self._installer is not None:
                report = self._installer.check(operation, generation)
            with checkpoint.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise UpdateConflict("checkpoint_changed")
            return report

        trial = _ProjectTrial(self._preflight, verify, lambda: owner._checkpoint_versions[checkpoint])
        if self._installer is None:
            return Installer("local-packages", trial)
        return replace(self._installer, check=trial)

    def activate(self, plan, signed, session, *, checkpoint, confirmed, require_restart=False):
        """Drain the old session, save a new recovery file, and test the proposed generation."""
        from . import Application
        if not isinstance(session, Application) or session.lifecycle.closed:
            raise ValueError("Expected a live application session.")
        if confirmed is not True:
            raise PermissionError("Explicit confirmation required.")
        binding = getattr(session, "_installation", None)
        if binding is not None and binding != (self.store.root, plan.current):
            raise UpdateConflict("session_generation")
        # A fresh open must be possible for either outcome using this same catalog.
        if any(item not in plan.catalog.artifacts for item in (*plan.current.artifacts, *plan.target)):
            raise UpdateConflict("catalog_generation")
        destination = _destination(checkpoint)
        if destination in session._checkpoint_versions or destination.exists() or destination.is_symlink():
            raise FileExistsError("Choose a fresh recovery checkpoint.")
        if destination.parent in (self.store._states, self.store._files.directory):
            raise ValueError("Separate project data from installation files.")

        def save():
            session.save_checkpoint(destination, sync_directory=True)
            return True

        return self.store.activate(plan, signed, self._adapter(destination, session), confirmed=confirmed,
                                   lifetime=session.lifecycle, save=save, require_restart=require_restart)

    def recover(self, name, *, checkpoint):
        """Observe a pending switch and rerun only a repeatable trial on the pinned checkpoint."""
        return self.store.recover(name, self._adapter(_destination(checkpoint)))

    @contextmanager
    def open(self, name, signed, checkpoint, *, audit_path=None):
        """Pin the confirmed generation and open a fresh session with new host grants."""
        from . import Application
        with self.store.open(name) as generation:
            with self.store._owner(name):
                state = self.store._load(name)
                if self.store._current(state) != generation:
                    raise UpdateConflict("stale_generation")
                self.store._trust(state, signed)
                available = self.store.planner.available(signed.catalog)
                if any(item not in available for item in generation.artifacts):
                    raise UpdateConflict("catalog_generation")
                self.store.planner.plan(generation, signed.catalog, tuple(a.release for a in generation.artifacts))
            with Application.open_checkpoint(checkpoint, resolver=self._resolver, audit_path=audit_path) as app:
                self._load(app, generation)
                app._installation = self.store.root, generation
                yield app
