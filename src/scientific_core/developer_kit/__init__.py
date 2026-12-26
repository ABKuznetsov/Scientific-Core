"""Build and validate declarative operation descriptions and local workflow plans."""

from ..contracts import InputRelation, OperationContract, Port
from ..identity import SchemaRef
from ..workflow import Step, Workflow


def operation_template(operation_id, version=1):
    """Generate an editable descriptor using the same shape as the discovery catalog."""
    return {"operation_id": operation_id, "version": version, "inputs": [], "outputs": [],
            "description": "", "parameters": None, "input_rules": [], "result_rules": []}


def build_contract(description):
    fields = dict(description)
    if "relations" in fields:
        if type(fields["relations"]) not in (list, tuple):
            raise TypeError("Expected a list of input relations.")
        fields["relations"] = tuple(InputRelation(**row) for row in fields["relations"])
    for direction in ("inputs", "outputs"):
        ports = []
        for port in fields[direction]:
            values = dict(port)
            values["schema"] = SchemaRef(**values["schema"])
            if values.get("semantics") is not None:
                from ..data import ScientificAxis, ScientificDataDescriptor
                labels = dict(values["semantics"])
                labels["axes"] = tuple(ScientificAxis(**axis) for axis in labels["axes"])
                values["semantics"] = ScientificDataDescriptor(**labels)
            if values.get("shape") is not None:
                if type(values["shape"]) not in (tuple, list):
                    raise TypeError("Expected shape dimensions.")
                values["shape"] = tuple(values["shape"])
            ports.append(Port(**values))
        fields[direction] = tuple(ports)
    if fields.get("parameters") is not None:
        fields["parameters"] = SchemaRef(**fields["parameters"])
    for rules in ("input_rules", "result_rules"):
        if rules in fields:
            if type(fields[rules]) not in (list, tuple):
                raise TypeError("Expected a list of rule IDs.")
            fields[rules] = tuple(fields[rules])
    return OperationContract(**fields)


def compose(plan, handlers):
    """Resolve named, host-approved actions. Planning never invokes an action."""
    steps = []
    for item in plan:
        if set(item) != {"id", "after", "action"} or type(item["after"]) not in (list, tuple):
            raise ValueError("Invalid workflow step.")
        steps.append(Step(item["id"], tuple(item["after"]), handlers[item["action"]]))
    return Workflow(steps)


def validate_contract(description, schemas):
    """Build a catalog descriptor and resolve every declared schema exactly."""
    contract = build_contract(description)
    for port in contract.inputs + contract.outputs:
        schemas.get(port.schema)
    if contract.parameters is not None:
        schemas.get(contract.parameters)
    return contract


# Public imports for independently distributed method implementations.
from ..identity import ContractRef
from ..provenance import MethodIdentity
from ..registry import Capability
