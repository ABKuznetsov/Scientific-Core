"""Plan project upgrades or prepare one explicit migration."""

from dataclasses import asdict, replace

from ..identity import ContractRef
from ..plugins import Selection
from ..provenance import Binding
from ..runtime import ValidationPolicy
from .evolution import ProjectMigrations


class MigrationRegistry(ProjectMigrations):
    def __init__(self, runtime, *, commands=None):
        super().__init__(runtime, commands)
        self._contracts = {}

    def register(self, contract_ref):
        """Declare a one-to-one same-type operation as an available migration."""
        if type(contract_ref) is not ContractRef:
            raise TypeError("Expected an exact contract reference.")
        contract = self._runtime.contracts.get(contract_ref.operation_id, contract_ref.version)
        if len(contract.inputs) != 1 or len(contract.outputs) != 1:
            raise ValueError("A migration requires one input and one output port.")
        source, target = contract.inputs[0], contract.outputs[0]
        if any(port.minimum != 1 or port.maximum != 1 for port in (source, target)):
            raise ValueError("Migration ports require exactly one revision.")
        if source.schema.type_id != target.schema.type_id or source.schema == target.schema:
            raise ValueError("Expected two distinct versions of the same type.")
        for port in (source, target):
            self._runtime.schemas.get(port.schema)
        self._contracts[contract_ref] = contract

    def catalog(self):
        return [{"contract": asdict(ref), "source": asdict(contract.inputs[0].schema),
                 "target": asdict(contract.outputs[0].schema)}
                for ref, contract in sorted(self._contracts.items(),
                                            key=lambda pair: (pair[0].operation_id, pair[0].version))]

    def prepare(self, project_id, run_id, selection, source_ref, parameters, *, select_output=False,
                adapter=None, cancelled=None, timeout=None):
        """Prepare a validated ProjectChange. The owner chooses when to accept it."""
        if type(selection) is not Selection:
            raise TypeError("Select an exact release for a migration.")
        return self._prepare_step(self._runtime, project_id, run_id, selection, source_ref, parameters,
                                  select_output=select_output, adapter=adapter, cancelled=cancelled, timeout=timeout)

    def _prepare_step(self, runtime, project_id, run_id, selection, source_ref, parameters, *,
                      select_output=False, adapter=None, cancelled=None, timeout=None):
        contract = self._contracts[selection.capability.contract]
        change = runtime.prepare(project_id, run_id, selection,
                                       (Binding(contract.inputs[0].role, source_ref),), parameters,
                                       validation=ValidationPolicy.REQUIRED, adapter=adapter,
                                       cancelled=cancelled, timeout=timeout)
        revision, = change.revisions
        if revision.ref.object_id != source_ref.object_id or revision.parents != (source_ref,):
            raise ValueError("Migration must derive a new revision of the same object from its input.")
        return replace(change, select=(revision.ref,)) if select_output else change
