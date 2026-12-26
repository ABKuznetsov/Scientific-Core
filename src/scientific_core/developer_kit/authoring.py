"""Offline authoring for a single operation from an exported SDK catalog."""

from ..identity import ContractRef, SchemaRef
from ..plugins.package import SDK_API, PackageManifest, build_package
from . import build_contract


def select_contract(catalog, operation, revision):
    if type(catalog["api_version"]) is not int or catalog["api_version"] != SDK_API:
        raise ValueError("Unsupported catalog API.")
    ref = ContractRef(operation, revision)
    matches = [row for row in catalog["contracts"]
               if row["operation_id"] == operation and row["version"] == revision]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one catalog entry for {ref}.")
    contract = build_contract(matches[0])
    schemas = {SchemaRef(row["type_id"], row["version"]) for row in catalog["schemas"]}
    required = {port.schema for port in contract.inputs + contract.outputs}
    if contract.parameters is not None:
        required.add(contract.parameters)
    if missing := required - schemas:
        raise ValueError(f"Catalog lacks schema descriptors: {missing}")
    return contract


def method_source(manifest):
    ref, = manifest.contracts
    return f'''from scientific_core.developer_kit import Capability, ContractRef, MethodIdentity


def run(inputs, parameters):
    raise NotImplementedError("Implement the operation before execution.")


def methods():
    method = MethodIdentity({ref.operation_id!r}, {manifest.provider_id!r}, {manifest.version!r})
    contract = ContractRef({ref.operation_id!r}, {ref.version!r})
    return ((Capability({manifest.provider_id!r}, method, contract), run),)
'''


def author_artifact(catalog, operation, revision, provider, version, source=None):
    """Return starter source or package bytes. Compilation never activates a method."""
    contract = select_contract(catalog, operation, revision)
    manifest = PackageManifest(provider, version, (contract.ref,))
    if source is None:
        return method_source(manifest)
    compile(source, "<provider>", "exec")
    return build_package(manifest, source)
