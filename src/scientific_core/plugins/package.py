"""Portable single-module packages for explicit activation by a trusted host."""

from dataclasses import dataclass
from hashlib import sha256
import json

from ..identity import ContentFingerprint, ContractRef
from ..identity.keys import _check_identifier
from ..release import Release


PACKAGE_FORMAT = 1
SDK_API = 1


@dataclass(frozen=True, slots=True)
class PackageManifest:
    provider_id: str
    version: str
    contracts: tuple[ContractRef, ...]
    sdk_api: int = SDK_API
    requires: tuple[Release, ...] = ()

    def __post_init__(self):
        _check_identifier(self.provider_id, "Provider ID")
        _check_identifier(self.version, "Package version")
        if type(self.sdk_api) is not int or self.sdk_api < 1:
            raise ValueError("Invalid SDK API version.")
        if type(self.contracts) is not tuple or not self.contracts:
            raise ValueError("Package must declare its contracts.")
        if any(type(ref) is not ContractRef for ref in self.contracts):
            raise TypeError("Expected exact contract references.")
        if type(self.requires) is not tuple or any(type(dep) is not Release for dep in self.requires):
            raise TypeError("Expected immutable exact release dependencies.")
        providers = {dep.provider_id for dep in self.requires}
        if self.provider_id in providers or len(providers) != len(self.requires):
            raise ValueError("Invalid or duplicate provider dependency.")
        if len(set(self.contracts)) != len(self.contracts):
            raise ValueError("Duplicate contract declaration.")


def build_package(manifest: PackageManifest, source: str) -> bytes:
    if type(manifest) is not PackageManifest or type(source) is not str:
        raise TypeError("Expected a manifest and Python source text.")
    document = {"format": PACKAGE_FORMAT, "provider": manifest.provider_id, "version": manifest.version,
                "sdk_api": manifest.sdk_api, "source": source,
                "contracts": [[ref.operation_id, ref.version] for ref in manifest.contracts]}
    if manifest.requires:
        document["format"] = 2
        document["requires"] = [_release_data(dep) for dep in manifest.requires]
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate package field.")
    return result


def _release_data(release):
    return [release.provider_id, release.version, release.digest.profile, release.digest.sha256]


def _release_from_data(value):
    if type(value) is not list or len(value) != 4:
        raise ValueError("Malformed release pin.")
    provider, version, profile, digest = value
    return Release(provider, version, ContentFingerprint(profile, digest))


def _read_package(artifact):
    if type(artifact) is not bytes:
        raise TypeError("Expected immutable package bytes.")
    doc = json.loads(artifact.decode("utf-8"), object_pairs_hook=_unique)
    if type(doc) is not dict:
        raise ValueError("Malformed package.")
    if type(doc.get("format")) is not int or doc["format"] not in (1, 2):
        raise ValueError("Unsupported package format.")
    fields = {"format", "provider", "version", "sdk_api", "source", "contracts"}
    if doc["format"] == 2:
        fields.add("requires")
    if set(doc) != fields or type(doc.get("requires", [])) is not list:
        raise ValueError("Malformed package fields.")
    requires = tuple(_release_from_data(value) for value in doc.get("requires", []))
    if type(doc["source"]) is not str or type(doc["contracts"]) is not list:
        raise ValueError("Malformed package contents.")
    refs = []
    for pair in doc["contracts"]:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("Malformed contract declaration.")
        refs.append(ContractRef(*pair))
    manifest = PackageManifest(doc["provider"], doc["version"], tuple(refs), doc["sdk_api"], requires)
    release = Release(manifest.provider_id, manifest.version, ContentFingerprint("raw-bytes-v1", sha256(artifact).hexdigest()))
    return manifest, release, doc["source"]


def inspect_package(artifact: bytes) -> tuple[PackageManifest, Release]:
    manifest, release, _ = _read_package(artifact)
    return manifest, release
