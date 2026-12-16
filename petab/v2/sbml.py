"""Functions for PEtab problems with SBML models."""

from __future__ import annotations

from .core import Problem
from .models.sbml_model import SbmlModel

__all__ = ["get_replaced_initial_assignment_targets"]


def get_replaced_initial_assignment_targets(problem: Problem) -> set[str]:
    """Get the SBML parameters whose initial assignments PEtab replaces.

    The parameter table entry of a model parameter replaces its initial
    assignment. Simulators can remove the initial assignments of the
    returned parameters, and set these parameters to their parameter table
    values instead.

    Mapping table aliases are resolved. Condition table targets are not
    included: a change replaces the target's value only in the experiments
    it applies to, while other experiments use the initial assignment.

    :param problem: The PEtab problem.
    :return: The model IDs of the parameters whose initial assignments are
        replaced. Empty for non-SBML models.
    :raises ValueError: If the problem has more than one model.
    """
    if not isinstance(problem.model, SbmlModel):
        return set()

    sbml_model = problem.model.sbml_model
    model_ids = {
        mapping.petab_id: mapping.model_id
        for mapping in problem.mappings
        if mapping.model_id
    }
    replaced = set()
    for parameter in problem.parameters:
        model_id = model_ids.get(parameter.id, parameter.id)
        if (
            sbml_model.getParameter(model_id) is not None
            and sbml_model.getInitialAssignmentBySymbol(model_id) is not None
        ):
            replaced.add(model_id)
    return replaced
