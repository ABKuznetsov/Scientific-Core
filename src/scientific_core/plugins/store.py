"""One local installation directory. Discovery never imports installed modules."""

from pathlib import Path
import json

from ..persistence.storage import write_atomic
from .package import inspect_package, _release_data, _release_from_data


class PackageStore:
    def __init__(self, directory, host):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._host = host

    def _path(self, release):
        return self.directory / (release.digest.sha256 + ".scipkg")

    def read(self, release):
        artifact = self._path(release).read_bytes()
        release.verify(artifact)
        if inspect_package(artifact)[1] != release:
            raise ValueError("Installed release identity mismatch.")
        return artifact

    def installed(self):
        result = []
        for path in sorted(self.directory.glob("*.scipkg")):
            release = inspect_package(path.read_bytes())[1]
            if self._path(release) != path:
                raise ValueError("Installed package checksum mismatch.")
            result.append(release)
        return tuple(sorted(result, key=lambda r: (r.provider_id, r.version, r.digest.sha256)))

    def install(self, expected, artifact):
        expected.verify(artifact)
        if inspect_package(artifact)[1] != expected:
            raise ValueError("Unexpected package identity.")
        path = self._path(expected)
        if path.exists():
            self.read(expected)
        else:
            write_atomic(path, artifact)

    def plan(self, releases):
        """Resolve exact transitive requirements from local artifacts, without code execution."""
        from graphlib import TopologicalSorter
        graph = TopologicalSorter()
        selected = {}
        pending = list(releases)
        while pending:
            pin = pending.pop()
            if pin.provider_id in selected:
                if selected[pin.provider_id] != pin:
                    raise ValueError("Incompatible dependency pins.")
                continue
            manifest, _ = inspect_package(self.read(pin))
            selected[pin.provider_id] = pin
            graph.add(pin, *manifest.requires)
            pending.extend(manifest.requires)
        return tuple(graph.static_order())

    def activate(self, releases, *, remember=False):
        plan = self.plan(releases)
        commit = (lambda: self._write_selection(plan)) if remember else None
        self._host._activate_packages(((r, self.read(r)) for r in plan), commit)
        return plan

    def save_selection(self, releases):
        self._write_selection(self.plan(releases))

    def _write_selection(self, pins):
        data = {"format": 1, "releases": [_release_data(r) for r in pins]}
        write_atomic(self.directory / "selection.json", json.dumps(data).encode("utf-8"))

    def selection(self):
        path = self.directory / "selection.json"
        if not path.exists():
            return ()
        data = json.loads(path.read_bytes())
        if (type(data) is not dict or set(data) != {"format", "releases"} or
                type(data["format"]) is not int or data["format"] != 1 or type(data["releases"]) is not list):
            raise ValueError("Invalid package selection.")
        return tuple(_release_from_data(value) for value in data["releases"])

    def uninstall(self, release):
        self.read(release)
        if release in self._host.active_releases() or release in self.selection():
            raise ValueError("Release is active or selected for a future session.")
        for other in self.installed():
            if release in inspect_package(self.read(other))[0].requires:
                raise ValueError("An installed package requires this release.")
        self._path(release).unlink()
