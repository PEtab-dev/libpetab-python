import os
import sys

import libsbml
import pandas as pd
import pytest

from petab.v1.C import LIN
from petab.v1.models.sbml_model import SbmlModel, sympify_sbml

sys.path.append(os.getcwd())
import petab.v1 as petab


def create_test_data():
    # Create test model and data files
    model = SbmlModel.from_antimony(
        "\n".join(
            [
                "compartment compartment_1 = 1",
                *(f"species species_{i} = 10 * {i}" for i in range(1, 6)),
                *(f"parameter_{i} = {i}" for i in range(1, 4)),
                "species_2 := 25",
                "species_5' = 1",
            ]
        )
    )

    condition_df = pd.DataFrame(
        {
            petab.CONDITION_ID: ["condition_1"],
            "parameter_3": ["parameter_2"],
            "species_1": [15],
            "species_2": [25],
            "species_3": ["parameter_1"],
            "species_4": ["not_a_model_parameter"],
            "species_5": [55],
            "compartment_1": [2],
        }
    )
    condition_df = condition_df.set_index([petab.CONDITION_ID])

    observable_df = pd.DataFrame(
        {
            petab.OBSERVABLE_ID: ["observable_1"],
            petab.OBSERVABLE_FORMULA: ["2 * species_1"],
        }
    )
    observable_df = observable_df.set_index([petab.OBSERVABLE_ID])

    measurement_df = pd.DataFrame(
        {
            petab.OBSERVABLE_ID: ["observable_1"],
            petab.SIMULATION_CONDITION_ID: ["condition_1"],
            petab.TIME: [0.0],
        }
    )

    parameter_df = pd.DataFrame(
        {
            petab.PARAMETER_ID: [
                "parameter_1",
                "parameter_2",
                "not_a_model_parameter",
            ],
            petab.PARAMETER_SCALE: [petab.LOG10] * 3,
            petab.NOMINAL_VALUE: [1.25, 2.25, 3.25],
            petab.ESTIMATE: [0, 1, 0],
        }
    )
    parameter_df = parameter_df.set_index([petab.PARAMETER_ID])

    return model, condition_df, observable_df, measurement_df, parameter_df


def check_model(condition_model):
    assert (
        condition_model.getSpecies("species_1").getInitialConcentration() == 15
    )
    assert (
        condition_model.getSpecies("species_2").getInitialConcentration() == 25
    )
    assert (
        condition_model.getSpecies("species_3").getInitialConcentration()
        == 1.25
    )
    assert (
        condition_model.getSpecies("species_4").getInitialConcentration()
        == 3.25
    )
    assert (
        condition_model.getSpecies("species_5").getInitialConcentration() == 55
    )
    assert condition_model.getRuleByVariable("species_5") is not None, (
        "RateRule was removed although it should have been kept"
    )
    assert len(condition_model.getListOfInitialAssignments()) == 0, (
        "InitialAssignment not removed"
    )
    assert condition_model.getCompartment("compartment_1").getSize() == 2.0
    assert condition_model.getParameter("parameter_1").getValue() == 1.25
    assert condition_model.getParameter("parameter_2").getValue() == 2.25
    assert condition_model.getParameter("parameter_3").getValue() == 2.25


def test_get_condition_specific_models():
    """Test for petab.sbml.get_condition_specific_models"""
    # retrieve test data
    (
        model,
        condition_df,
        observable_df,
        measurement_df,
        parameter_df,
    ) = create_test_data()

    petab_problem = petab.Problem(
        model=model,
        condition_df=condition_df,
        observable_df=observable_df,
        measurement_df=measurement_df,
        parameter_df=parameter_df,
    )

    # create SBML model for condition with parameters updated from problem
    with pytest.warns(
        UserWarning,
        match="An SBML rule was removed to set the "
        "component species_2 to a constant value.",
    ):
        _, condition_model = petab.get_model_for_condition(
            petab_problem, "condition_1"
        )

    check_model(condition_model)


def test_get_model_for_condition_zero_values():
    """Parameter values of 0 are applied, and rules for them are removed."""
    model = SbmlModel.from_antimony(
        "k_fixed = 5; k_est = 5; k_cond = 5; k_ia = 2 * 3;"
        "x = 1; x' = -(k_fixed + k_est + k_cond + k_ia) * x"
    )
    problem = petab.Problem(model=model)
    problem.add_condition("c1", k_cond=0.0)
    problem.add_observable("obs", "x", noise_formula=1)
    problem.add_measurement("obs", "c1", time=1.0, measurement=0.5)
    problem.add_parameter("k_fixed", estimate=False, nominal_value=0.0)
    problem.add_parameter("k_est", nominal_value=0.0, lb=0, ub=10)
    problem.add_parameter("k_ia", estimate=False, nominal_value=0.0)

    _, condition_model = petab.get_model_for_condition(problem, "c1")

    for parameter_id in ("k_fixed", "k_est", "k_cond", "k_ia"):
        assert condition_model.getParameter(parameter_id).getValue() == 0.0
    assert condition_model.getNumInitialAssignments() == 0
    assert condition_model.getParameter("x").getValue() == 1.0


def test_sbml_model_get_referenced_ids():
    """Test that IDs referred to in any math or as a conversion factor are
    found, and IDs that are only defined are not."""
    model = SbmlModel.from_antimony("""
        species S1, S2;
        S1 = 1; S2 = 0;
        k1 = 1; k2 = 2; k3 = 3; cf = 1; unused = 4;
        R1: S1 -> S2; k1 * S1;
        k4 := k2 * time;
        E1: at time > k3: S1 = 0;
    """)
    model.sbml_model.getSpecies("S2").setConversionFactor("cf")

    ids = model.get_referenced_ids()

    assert {"S1", "k1", "k2", "k3", "cf"} <= ids
    assert not {"unused", "k4", "S2"} & ids


def test_sbml_model_repr():
    sbml_document = libsbml.SBMLDocument()
    sbml_model = sbml_document.createModel()
    sbml_model.setId("test")
    petab_model = SbmlModel(sbml_model)
    assert repr(petab_model) == "<SbmlModel 'test'>"


def test_sbml_from_to_ant():
    ant_model = """
    model test
        R1: S1 -> S2; k1*S1
        k1 = 1
    end
    """
    petab_model = SbmlModel.from_antimony(ant_model)
    assert petab_model.model_id == "test"
    assert petab_model.get_parameter_value("k1") == 1.0
    assert set(petab_model.get_valid_parameters_for_parameter_table()) == {
        "k1"
    }

    # convert back to antimony
    assert "R1: S1 -> S2; k1*S1" in petab_model.to_antimony()


def test_sympify_sbml_modulo():
    """SBML's ``%`` follows C semantics (result has the sign of the
    dividend), unlike Python's ``%`` (result has the sign of the divisor).

    Naively converting the SBML math to a string and handing it to
    ``sympy.sympify`` therefore silently produces a wrong result (gh-283).
    """
    sbml_document = libsbml.SBMLDocument(3, 2)
    sbml_model = sbml_document.createModel()
    parameter = sbml_model.createParameter()
    parameter.setId("e")
    parameter.setConstant(False)
    initial_assignment = sbml_model.createInitialAssignment()
    initial_assignment.setSymbol("e")
    initial_assignment.setMath(libsbml.parseL3Formula("-5 % 3"))

    assert sympify_sbml(initial_assignment).doit() == -2


def test_get_replaced_initial_assignment_targets():
    """Parameter table entries replace initial assignments of model
    parameters."""
    model = SbmlModel.from_antimony(
        """
        k_base = 1.5
        # listed in the parameter table
        k_table = k_base + 1
        k_table_num = 2 * 3
        k_table_plain = 1
        k_rate = k_base + 1
        k_rate' = 1
        # not listed in the parameter table
        k_unlisted = k_base + 1
        k_cond = k_base + 1
        x = k_base
        x' = -k_base * x
        """
    )
    problem = petab.Problem(model=model)
    for par_id in (
        "k_base",
        "k_table",
        "k_table_num",
        "k_table_plain",
        "k_rate",
    ):
        problem.add_parameter(par_id, nominal_value=1, scale=LIN)
    problem.add_condition("c1", k_cond=1)
    problem.add_observable("obs", "x", noise_formula="1")
    problem.add_measurement("obs", "c1", 1.0, 1.0)

    get_targets = petab.sbml.get_replaced_initial_assignment_targets
    expected = {"k_table", "k_table_num"}
    assert get_targets(problem) == expected

    # consistent with the parameter mapping
    ((_, par_map, _, _),) = (
        problem.get_optimization_to_simulation_parameter_mapping()
    )
    for par_id in ("k_table", "k_table_num", "k_rate", "k_unlisted"):
        if par_id in expected:
            assert par_map[par_id] == par_id
        else:
            assert par_id not in par_map

    # no parameter table
    assert get_targets(petab.Problem(model=model)) == set()

    # no model
    problem.model = None
    assert get_targets(problem) == set()
