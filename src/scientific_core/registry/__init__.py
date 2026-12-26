"""Runtime catalog of declared operation implementations."""

from dataclasses import asdict, dataclass

from ..contracts import ContractRegistry
from ..identity import ContractRef
from ..identity.keys import _check_identifier
from ..provenance import MethodIdentity


@dataclass(frozen=True, slots=True)
class Capability:
    provider_id: str
    method: MethodIdentity
    contract: ContractRef

    def __post_init__(self):
        _check_identifier(self.provider_id, "Provider ID")
        if type(self.method) is not MethodIdentity or type(self.contract) is not ContractRef:
            raise TypeError("Expected an implementation identity and an exact contract reference.")


class CapabilityRegistry:
    def __init__(self, contracts: ContractRegistry):
        self._contracts = contracts
        self._entries: dict[tuple[str, str, str, str, str, int], Capability] = {}

    def register(self, capability: Capability) -> None:
        if type(capability) is not Capability:
            raise TypeError("Expected a Capability.")
        ref = capability.contract
        self._contracts.get(ref.operation_id, ref.version)
        method = capability.method
        key = (capability.provider_id, method.method_id, method.implementation_id,
               method.version, ref.operation_id, ref.version)
        if self._entries.setdefault(key, capability) != capability:
            raise ValueError("Conflicting implementation for this provider and contract.")

    def discover(self, contract: ContractRef | None = None, *,
                 provider_id: str | None = None, include_extensions=False) -> tuple[Capability, ...]:
        """Return exact matches by default. Extensions require explicit opt-in."""
        if type(include_extensions) is not bool:
            raise TypeError("Expected a boolean extension policy.")
        allowed = {contract}
        if include_extensions:
            if type(contract) is not ContractRef:
                raise TypeError("Extensions require an exact base contract.")
            self._contracts.get(contract.operation_id, contract.version)
            allowed.update(c.ref for c in self._contracts.discover()
                           if c.operation_id == contract.operation_id and c.version > contract.version
                           and self._contracts.compare(contract, c).compatible)
        return tuple(self._entries[key] for key in sorted(self._entries)
                     if (contract is None or self._entries[key].contract in allowed)
                     and (provider_id is None or self._entries[key].provider_id == provider_id))

    def catalog(self) -> list[dict]:
        return [asdict(entry) for entry in self.discover()]
