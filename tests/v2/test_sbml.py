from petab.v2 import Problem
from petab.v2.models.sbml_model import SbmlModel
from petab.v2.sbml import get_replaced_initial_assignment_targets


def test_get_replaced_initial_assignment_targets():
    """Parameter table entries replace initial assignments of model
    parameters, also if listed via the mapping table."""
    problem = Problem()
    problem.model = SbmlModel.from_antimony(
        """
        species A = 1
        species B = p
        p = 2
        k = 2 * p
        Max = p + 1
        k_num = 2 * 3
        q = p + 3
        R1: A -> ; k * Max * k_num * q * A
        """
    )
    problem.add_parameter("p", estimate=True, lb=1, ub=10)
    problem.add_parameter("k", estimate=False, nominal_value=5)
    problem.add_parameter("k_num", estimate=True, lb=1, ub=10)
    # `Max` is not a valid PEtab ID (reserved keyword), so it can only be
    # referenced via a mapping table alias
    problem.add_mapping("k2", "Max")
    problem.add_parameter("k2", estimate=False, nominal_value=7)
    assert problem.validate().has_errors() is False

    assert get_replaced_initial_assignment_targets(problem) == {
        "k",
        "Max",
        "k_num",
    }

    # no parameter table entries
    problem.parameter_tables = []
    assert get_replaced_initial_assignment_targets(problem) == set()
