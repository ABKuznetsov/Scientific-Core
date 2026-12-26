"""Pure, bounded planning of independent local installations. No I/O or imports of artifacts."""
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
import json
from math import isfinite
import re

from ..identity import ContentFingerprint, ContractRef
from ..identity.keys import _check_identifier
from ..release import Release
from ..resources import Resources
from ..transport import DataRef
from ..transport.chunks import ChunkManifest, ChunkRef
from ..transport.egress import EgressPolicy


class UpdateConflict(ValueError):
    def __init__(self, reason, component="", options=("defer",)):
        self.reason, self.component, self.options = reason, component, options
        super().__init__(f"{reason} ({component})")


def _version(version):
    match = re.fullmatch(r"((?:0|[1-9][0-9]*)(?:[.](?:0|[1-9][0-9]*)){0,3})(?:(a|b|rc)(0|[1-9][0-9]*))?", version)
    if not match:
        raise ValueError("Expected decimal version fields and an optional aN, bN or rcN suffix.")
    parts = tuple(map(int, match[1].split(".")))
    stage = ("a", "b", "rc", None).index(match[2])
    return parts + (0,) * (4 - len(parts)) + (stage, int(match[3] or 0))


def _sequence(items, kind, limit=1024):
    if type(items) is not tuple or len(items) > limit or any(type(i) is not kind for i in items):
        raise ValueError(f"Expected a bounded tuple of {kind.__name__}.")


def _quantity(number, minimum=0):
    if type(number) is not int or not minimum <= number < 2**63:
        raise ValueError("Invalid manifest quantity.")


def _requirements(sdk, contracts, formats, resources):
    _quantity(sdk, 1)
    _sequence(contracts, ContractRef)
    _sequence(formats, str)
    for name in formats:
        _check_identifier(name, "Format")
    if type(resources) is not Resources:
        raise TypeError("Expected resource requirements.")


@dataclass(frozen=True, slots=True)
class Artifact:
    release: Release
    size: int
    owner: str
    platform: str
    architecture: str
    requires: tuple[Release, ...] = ()
    sdk: int = 1
    contracts: tuple[ContractRef, ...] = ()
    formats: tuple[str, ...] = ()
    resources: Resources = Resources()
    optional: bool = False
    chunks: ChunkManifest | None = None
    base: Release | None = None

    def __post_init__(self):
        if type(self.release) is not Release or type(self.optional) is not bool:
            raise TypeError("Invalid release or optional flag.")
        _version(self.release.version)
        for value in (self.owner, self.platform, self.architecture):
            _check_identifier(value, "Artifact identifier")
        _quantity(self.size, 1)
        _requirements(self.sdk, self.contracts, self.formats, self.resources)
        _sequence(self.requires, Release)
        if len({r.provider_id for r in self.requires}) != len(self.requires):
            raise ValueError("Ambiguous dependency.")
        if self.chunks is not None and (type(self.chunks) is not ChunkManifest or
                                        self.chunks.logical != self.ref or len(self.chunks.blocks) > 65536):
            raise ValueError("Inconsistent chunk manifest.")
        if self.base is not None and (type(self.base) is not Release or self.chunks is None
                                      or self.base.provider_id != self.name):
            raise ValueError("Invalid delta base.")
        if self.release.digest.profile != "raw-bytes-v1":
            raise ValueError("Expected raw artifact digest.")

    @property
    def name(self):
        return self.release.provider_id

    @property
    def ref(self):
        return DataRef(self.release.digest, self.size)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _release(row):
    return Release(row["provider_id"], row["version"], ContentFingerprint(**row["digest"]))


def _ref(row):
    return DataRef(ContentFingerprint(**row["fingerprint"]), row["size"])


def _artifact(row):
    data = dict(row)
    data["release"] = _release(data["release"])
    data["requires"] = tuple(map(_release, data["requires"]))
    data["contracts"] = tuple(ContractRef(**v) for v in data["contracts"])
    data["formats"] = tuple(data["formats"])
    resources = dict(data["resources"])
    resources["units"] = tuple(map(tuple, resources["units"]))
    data["resources"] = Resources(**resources)
    if data["base"] is not None:
        data["base"] = _release(data["base"])
    chunks = data["chunks"]
    if chunks is not None:
        data["chunks"] = ChunkManifest(_ref(chunks["logical"]), tuple(
            ChunkRef(_ref(b["logical"]), _ref(b["stored"]), b["codec"]) for b in chunks["blocks"]))
    return Artifact(**data)


@dataclass(frozen=True, slots=True)
class Catalog:
    channel: str
    serial: int
    expires: int
    artifacts: tuple[Artifact, ...]
    scheme: str = "numeric-v1"

    def __post_init__(self):
        _check_identifier(self.channel, "Channel")
        _quantity(self.serial, 1)
        _quantity(self.expires, 1)
        _sequence(self.artifacts, Artifact)
        if self.scheme != "numeric-v1":
            raise ValueError("Unsupported version scheme.")

    def encode(self):
        data = _encode({"format": 1, **asdict(self)})
        if len(data) > 8 * 1024**2:
            raise ValueError("Catalog too large.")
        return data

    @classmethod
    def decode(cls, data):
        if type(data) is not bytes or len(data) > 8 * 1024**2:
            raise ValueError("Invalid catalog size.")
        try:
            row = json.loads(data)
            row.pop("format")
            row["artifacts"] = tuple(map(_artifact, row["artifacts"]))
            catalog = cls(**row)
            if catalog.encode() != data:
                raise ValueError("Noncanonical catalog.")
            return catalog
        except (TypeError, KeyError, AttributeError, RecursionError, ValueError) as error:
            raise ValueError("Invalid catalog.") from error


@dataclass(frozen=True, slots=True)
class SignedCatalog:
    catalog: Catalog
    key_id: str
    signature: bytes

    def __post_init__(self):
        _check_identifier(self.key_id, "Key ID")
        if type(self.catalog) is not Catalog or type(self.signature) is not bytes or not 1 <= len(self.signature) <= 65536:
            raise ValueError("Expected a catalog and a detached signature.")


@dataclass(frozen=True, slots=True)
class UpdatePolicy:
    channel: str
    platform: str
    architecture: str
    sdk: int = 1
    contracts: tuple[ContractRef, ...] = ()
    formats: tuple[str, ...] = ()
    resources: Resources = Resources()
    max_items: int = 256
    max_bytes: int = 1024**3
    egress: EgressPolicy | None = None
    delay: float = 0
    timeout: float = 30

    def __post_init__(self):
        for value in (self.channel, self.platform, self.architecture):
            _check_identifier(value, "Policy")
        _requirements(self.sdk, self.contracts, self.formats, self.resources)
        _quantity(self.max_items, 1)
        _quantity(self.max_bytes, 1)
        if self.egress is not None and type(self.egress) is not EgressPolicy:
            raise TypeError("Expected an egress policy.")
        if any(type(n) not in (int, float) or not isfinite(n) or n < 0 for n in (self.delay, self.timeout)) or not self.timeout:
            raise ValueError("Invalid update schedule.")


@dataclass(frozen=True, slots=True)
class Generation:
    installation: str
    generation: str = "initial"
    artifacts: tuple[Artifact, ...] = ()

    def __post_init__(self):
        _check_identifier(self.installation, "Installation")
        _check_identifier(self.generation, "Generation")
        _sequence(self.artifacts, Artifact)
        if len({a.name for a in self.artifacts}) != len(self.artifacts):
            raise ValueError("Duplicate installed component.")


@dataclass(frozen=True, slots=True)
class UpdatePlan:
    current: Generation
    catalog: Catalog
    roots: tuple[Release, ...]
    disable: tuple[str, ...]
    target: tuple[Artifact, ...]

    @property
    def changed(self):
        return tuple(a for a in self.target if a not in self.current.artifacts)


class UpdatePlanner:
    def __init__(self, policy):
        if type(policy) is not UpdatePolicy:
            raise TypeError("Expected UpdatePolicy.")
        self.policy = policy

    def available(self, catalog):
        p = self.policy
        if type(catalog) is not Catalog or catalog.channel != p.channel:
            raise UpdateConflict("channel")
        index = {}
        for a in catalog.artifacts:
            if (a.platform, a.architecture) != (p.platform, p.architecture):
                continue
            key = a.name, _version(a.release.version)
            if key in index:
                raise UpdateConflict("ambiguous", a.name)
            index[key] = a
        return tuple(index[k] for k in sorted(index))

    def plan(self, current, catalog, roots, *, disable=()):
        """Resolve exact transitive pins and preserve every unmentioned component."""
        if type(current) is not Generation:
            raise TypeError("Expected an installation generation.")
        _sequence(roots, Release)
        _sequence(disable, str)
        p = self.policy
        pin = {a.release: a for a in self.available(catalog)}
        previous = {a.name: a for a in current.artifacts}
        for name in disable:
            if name not in previous or not previous[name].optional:
                raise UpdateConflict("required", name)
        selected = {}
        pending = list(roots)
        while pending:
            release = pending.pop()
            name = release.provider_id
            if name in selected:
                if selected[name].release != release:
                    raise UpdateConflict("conflicting_pins", name, ("defer", "update_together"))
                continue
            item = pin.get(release)
            old = previous.get(name)
            if item is None and old and release == old.release:
                item = old
            if item is None or name in disable:
                raise UpdateConflict("missing", name)
            if old:
                if item.owner != old.owner:
                    raise UpdateConflict("owner", name)
                if item != old and _version(release.version) <= _version(old.release.version):
                    raise UpdateConflict("downgrade_or_repack", name)
            selected[name] = item
            pending.extend(item.requires)
        for name, old in previous.items():
            if name not in disable:
                selected.setdefault(name, old)
        if len(selected) > min(1024, p.max_items) or sum(a.size for a in selected.values()) > p.max_bytes:
            raise UpdateConflict("capacity")
        graph = TopologicalSorter()
        for name in sorted(selected):
            item = selected[name]
            options = ("defer", "update_together") + (("disable",) if item.optional else ())
            if (item.platform, item.architecture) != (p.platform, p.architecture):
                raise UpdateConflict("platform", name, options)
            if item.sdk != p.sdk or not set(item.contracts) <= set(p.contracts) or not set(item.formats) <= set(p.formats):
                raise UpdateConflict("compatibility", name, options)
            if item.resources.exceeds(p.resources):
                raise UpdateConflict("resources", name, options)
            for dep in item.requires:
                if dep.provider_id not in selected or selected[dep.provider_id].release != dep:
                    raise UpdateConflict("dependency", name, options)
            graph.add(name, *(dep.provider_id for dep in item.requires))
        try:
            ordered = tuple(selected[name] for name in graph.static_order())
        except CycleError as error:
            raise UpdateConflict("cycle") from error
        return UpdatePlan(current, catalog, roots, disable, ordered)
