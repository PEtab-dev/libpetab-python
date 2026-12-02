import os
from math import nan

import numpy as np
import pandas as pd
import pytest

import petab.v1 as petab
from petab import ENV_NUM_THREADS
from petab.v1.C import *
from petab.v1.models.sbml_model import SbmlModel
from petab.v1.parameter_mapping import _apply_parameter_table

# import fixtures
pytest_plugins = [
    "tests.v1.test_petab",
]


class TestGetSimulationToOptimizationParameterMapping:
    @staticmethod
    def test_no_condition_specific(condition_df_2_conditions):
        # Trivial case - no condition-specific parameters

        condition_df = condition_df_2_conditions

        measurement_df = pd.DataFrame(
            data={
                OBSERVABLE_ID: ["obs1", "obs2"],
                SIMULATION_CONDITION_ID: ["condition1", "condition2"],
                PREEQUILIBRATION_CONDITION_ID: ["", ""],
                OBSERVABLE_PARAMETERS: ["", ""],
                NOISE_PARAMETERS: ["", ""],
            }
        )

        model = SbmlModel.from_antimony(
            "dynamicParameter1 = 1.0; "
            "dynamicParameter2 = 2.0; "
            "dynamicParameter3 = 3.0; "
            # add species, which will have initial concentration in condition
            #  table but which should not show up in mapping
            "species someSpecies = 1.0"
        )

        condition_df["someSpecies"] = [0.0, 0.0]

        # Test without parameter table
        expected = [
            (
                {},
                {
                    "dynamicParameter1": 1.0,
                    "dynamicParameter2": 2.0,
                    "dynamicParameter3": 3.0,
                    "fixedParameter1": 1.0,
                },
                {},
                {
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LIN,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
            (
                {},
                {
                    "dynamicParameter1": 1.0,
                    "dynamicParameter2": 2.0,
                    "dynamicParameter3": 3.0,
                    "fixedParameter1": 2.0,
                },
                {},
                {
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LIN,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            model=model,
            measurement_df=measurement_df,
            condition_df=condition_df,
        )
        assert actual == expected

        # Test with parameter table
        parameter_df = pd.DataFrame(
            data={
                PARAMETER_ID: [
                    "dynamicParameter1",
                    "dynamicParameter2",
                    "dynamicParameter3",
                ],
                ESTIMATE: [0, 1, 1],
                NOMINAL_VALUE: [11.0, 12.0, None],
                PARAMETER_SCALE: [LOG, LOG10, LIN],
            }
        )
        parameter_df = parameter_df.set_index(PARAMETER_ID)

        expected = [
            (
                {},
                {
                    "dynamicParameter1": 11.0,
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 1.0,
                },
                {},
                {
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
            (
                {},
                {
                    "dynamicParameter1": 11.0,
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 2.0,
                },
                {},
                {
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            model=model,
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
        )

        assert actual == expected

        # Test with applied scaling

        expected = [
            (
                {},
                {
                    "dynamicParameter1": np.log(11.0),
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 1.0,
                },
                {},
                {
                    "dynamicParameter1": LOG,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
            (
                {},
                {
                    "dynamicParameter1": np.log(11.0),
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 2.0,
                },
                {},
                {
                    "dynamicParameter1": LOG,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            model=model,
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            scaled_parameters=True,
        )

        assert actual == expected

        # Test without fixed overrides

        expected = [
            (
                {},
                {
                    "dynamicParameter1": "dynamicParameter1",
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 1.0,
                },
                {},
                {
                    "dynamicParameter1": LOG,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
            (
                {},
                {
                    "dynamicParameter1": "dynamicParameter1",
                    "dynamicParameter2": "dynamicParameter2",
                    "dynamicParameter3": "dynamicParameter3",
                    "fixedParameter1": 2.0,
                },
                {},
                {
                    "dynamicParameter1": LOG,
                    "dynamicParameter2": LOG10,
                    "dynamicParameter3": LIN,
                    "fixedParameter1": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            model=model,
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            fill_fixed_parameters=False,
        )

        assert actual == expected

    @staticmethod
    def test_all_override(condition_df_2_conditions):
        # Condition-specific parameters overriding original parameters
        condition_df = condition_df_2_conditions
        model = SbmlModel.from_antimony(
            "dynamicParameter1 = 0.0; dynamicParameter2 = 0.0"
        )

        measurement_df = pd.DataFrame(
            data={
                OBSERVABLE_ID: ["obs1", "obs2", "obs1", "obs2"],
                SIMULATION_CONDITION_ID: [
                    "condition1",
                    "condition1",
                    "condition2",
                    "condition2",
                ],
                PREEQUILIBRATION_CONDITION_ID: ["", "", "", ""],
                OBSERVABLE_PARAMETERS: [
                    "obs1par1override;obs1par2cond1override",
                    "obs2par1cond1override",
                    "obs1par1override;obs1par2cond2override",
                    "obs2par1cond2override",
                ],
                NOISE_PARAMETERS: ["", "", "", ""],
            }
        )

        parameter_df = pd.DataFrame(
            data={
                PARAMETER_ID: [
                    "dynamicParameter1",
                    "dynamicParameter2",
                    "obs1par1override",
                    "obs1par2cond1override",
                    "obs1par2cond2override",
                    "obs2par1cond1override",
                    "obs2par1cond2override",
                ],
                ESTIMATE: [1] * 7,
            }
        )
        parameter_df = parameter_df.set_index(PARAMETER_ID)

        expected = [
            (
                {},
                {
                    "fixedParameter1": 1.0,
                    "dynamicParameter1": "dynamicParameter1",
                    "dynamicParameter2": "dynamicParameter2",
                    "observableParameter1_obs1": "obs1par1override",
                    "observableParameter2_obs1": "obs1par2cond1override",
                    "observableParameter1_obs2": "obs2par1cond1override",
                },
                {},
                {
                    "fixedParameter1": LIN,
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LIN,
                    "observableParameter1_obs1": LIN,
                    "observableParameter2_obs1": LIN,
                    "observableParameter1_obs2": LIN,
                },
            ),
            (
                {},
                {
                    "fixedParameter1": 2.0,
                    "dynamicParameter1": "dynamicParameter1",
                    "dynamicParameter2": "dynamicParameter2",
                    "observableParameter1_obs1": "obs1par1override",
                    "observableParameter2_obs1": "obs1par2cond2override",
                    "observableParameter1_obs2": "obs2par1cond2override",
                },
                {},
                {
                    "fixedParameter1": LIN,
                    "dynamicParameter1": LIN,
                    "dynamicParameter2": LIN,
                    "observableParameter1_obs1": LIN,
                    "observableParameter2_obs1": LIN,
                    "observableParameter1_obs2": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            model=model,
            parameter_df=parameter_df,
        )
        assert actual == expected

        # For one case we test parallel execution, which must yield the same
        # result
        os.environ[ENV_NUM_THREADS] = "4"
        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            model=model,
            parameter_df=parameter_df,
        )
        assert actual == expected

    @staticmethod
    def test_partial_override(condition_df_2_conditions):
        # Condition-specific parameters, keeping original parameters
        condition_df = pd.DataFrame(
            data={
                "conditionId": ["condition1", "condition2"],
                "conditionName": ["", "Condition 2"],
                "fixedParameter1": [1.0, 2.0],
                "fixedParameter2": [nan, 2.5],
            }
        )
        condition_df = condition_df.set_index("conditionId")

        model = SbmlModel.from_antimony(
            """
            fixedParameter1 = 0.5
            fixedParameter2 = 1.0
            dynamicParameter1 = 0.0
            observableParameter1_obs1 = 0.0
            observableParameter2_obs1 = 0.0
            observableParameter1_obs2 = 0.0
            """
        )

        measurement_df = pd.DataFrame(
            data={
                OBSERVABLE_ID: ["obs1", "obs2", "obs1", "obs2"],
                SIMULATION_CONDITION_ID: [
                    "condition1",
                    "condition1",
                    "condition2",
                    "condition2",
                ],
                PREEQUILIBRATION_CONDITION_ID: ["", "", "", ""],
                OBSERVABLE_PARAMETERS: [
                    "obs1par1override;obs1par2cond1override",
                    "",
                    "obs1par1override;obs1par2cond2override",
                    "obs2par1cond2override",
                ],
                NOISE_PARAMETERS: ["", "", "", ""],
            }
        )

        parameter_df = pd.DataFrame(
            data={
                PARAMETER_ID: [
                    "dynamicParameter1",
                    "obs1par1override",
                    "obs1par2cond1override",
                    "obs1par2cond2override",
                    "obs2par1cond2override",
                ],
                ESTIMATE: [1, 1, 1, 1, 1],
            }
        )
        parameter_df = parameter_df.set_index(PARAMETER_ID)

        expected = [
            (
                {},
                {
                    "fixedParameter1": 1.0,
                    "fixedParameter2": 1.0,
                    "dynamicParameter1": "dynamicParameter1",
                    "observableParameter1_obs1": "obs1par1override",
                    "observableParameter2_obs1": "obs1par2cond1override",
                    "observableParameter1_obs2": np.nan,
                },
                {},
                {
                    "fixedParameter1": LIN,
                    "fixedParameter2": LIN,
                    "dynamicParameter1": LIN,
                    "observableParameter1_obs1": LIN,
                    "observableParameter2_obs1": LIN,
                    "observableParameter1_obs2": LIN,
                },
            ),
            (
                {},
                {
                    "fixedParameter1": 2.0,
                    "fixedParameter2": 2.5,
                    "dynamicParameter1": "dynamicParameter1",
                    "observableParameter1_obs1": "obs1par1override",
                    "observableParameter2_obs1": "obs1par2cond2override",
                    "observableParameter1_obs2": "obs2par1cond2override",
                },
                {},
                {
                    "fixedParameter1": LIN,
                    "fixedParameter2": LIN,
                    "dynamicParameter1": LIN,
                    "observableParameter1_obs1": LIN,
                    "observableParameter2_obs1": LIN,
                    "observableParameter1_obs2": LIN,
                },
            ),
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            model=model,
            parameter_df=parameter_df,
        )

        # Comparison with NaN containing expected results fails after pickling!
        # Need to test first for correct NaNs, then for the rest.
        assert np.isnan(expected[0][1]["observableParameter1_obs2"])
        assert np.isnan(actual[0][1]["observableParameter1_obs2"])
        expected[0][1]["observableParameter1_obs2"] = 0.0
        actual[0][1]["observableParameter1_obs2"] = 0.0

        assert actual == expected

    @staticmethod
    def test_parameterized_condition_table():
        condition_df = pd.DataFrame(
            data={
                CONDITION_ID: ["condition1", "condition2", "condition3"],
                CONDITION_NAME: ["", "Condition 2", ""],
                "dynamicParameter1": [
                    "dynamicOverride1_1",
                    "dynamicOverride1_2",
                    0,
                ],
            }
        )
        condition_df = condition_df.set_index(CONDITION_ID)

        measurement_df = pd.DataFrame(
            data={
                SIMULATION_CONDITION_ID: [
                    "condition1",
                    "condition2",
                    "condition3",
                ],
                OBSERVABLE_ID: ["obs1", "obs2", "obs1"],
                OBSERVABLE_PARAMETERS: "",
                NOISE_PARAMETERS: "",
            }
        )

        parameter_df = pd.DataFrame(
            data={
                PARAMETER_ID: ["dynamicOverride1_1", "dynamicOverride1_2"],
                PARAMETER_NAME: ["", "..."],
                ESTIMATE: [1, 1],
            }
        )
        parameter_df = parameter_df.set_index(PARAMETER_ID)

        model = SbmlModel.from_antimony("dynamicParameter1 = 1.0")

        assert petab.get_model_parameters(model.sbml_model) == [
            "dynamicParameter1"
        ]

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            model=model,
        )

        expected = [
            (
                {},
                {"dynamicParameter1": "dynamicOverride1_1"},
                {},
                {"dynamicParameter1": LIN},
            ),
            (
                {},
                {"dynamicParameter1": "dynamicOverride1_2"},
                {},
                {"dynamicParameter1": LIN},
            ),
            ({}, {"dynamicParameter1": 0}, {}, {"dynamicParameter1": LIN}),
        ]

        assert actual == expected

    @staticmethod
    def test_parameterized_condition_table_changed_scale():
        """Test overriding a dynamic parameter `overridee` with
        - a log10 parameter to be estimated (condition 1)
        - lin parameter not estimated (condition2)
        - log10 parameter not estimated (condition 3)
        - constant override (condition 4)
        """
        # overridden parameter
        overridee_id = "overridee"

        # set up model
        model = SbmlModel.from_antimony(f"{overridee_id} = 2.0")
        assert petab.get_model_parameters(model.sbml_model) == [overridee_id]
        assert petab.get_model_parameters(
            model.sbml_model, with_values=True
        ) == {overridee_id: 2.0}

        # set up condition table
        condition_df = pd.DataFrame(
            data={
                CONDITION_ID: [
                    "condition1",
                    "condition2",
                    "condition3",
                    "condition4",
                ],
                overridee_id: [
                    "dynamicOverrideLog10",
                    "fixedOverrideLin",
                    "fixedOverrideLog10",
                    10.0,
                ],
            }
        )
        condition_df = condition_df.set_index("conditionId")

        # set up measurement table
        measurement_df = pd.DataFrame(
            data={
                SIMULATION_CONDITION_ID: [
                    "condition1",
                    "condition2",
                    "condition3",
                    "condition4",
                ],
                OBSERVABLE_ID: ["obs1", "obs2", "obs1", "obs2"],
                OBSERVABLE_PARAMETERS: "",
                NOISE_PARAMETERS: "",
            }
        )

        # set up parameter table
        parameter_df = pd.DataFrame(
            data={
                PARAMETER_ID: [
                    "dynamicOverrideLog10",
                    "fixedOverrideLin",
                    "fixedOverrideLog10",
                ],
                ESTIMATE: [1, 0, 0],
                NOMINAL_VALUE: [np.nan, -2, 1000],
                PARAMETER_SCALE: [LOG10, LIN, LOG10],
            }
        )
        parameter_df = parameter_df.set_index(PARAMETER_ID)

        # test without preequilibration condition; unscaled known parameters

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            model=model,
        )

        expected = [
            (
                {},
                {overridee_id: "dynamicOverrideLog10"},
                {},
                {overridee_id: LOG10},
            ),
            ({}, {overridee_id: -2.0}, {}, {overridee_id: LIN}),
            # not scaled:
            ({}, {overridee_id: 1000.0}, {}, {overridee_id: LIN}),
            ({}, {overridee_id: 10.0}, {}, {overridee_id: LIN}),
        ]

        assert actual == expected

        # test without preequilibration condition; scaled known parameters

        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            model=model,
            scaled_parameters=True,
        )

        expected = [
            (
                {},
                {overridee_id: "dynamicOverrideLog10"},
                {},
                {overridee_id: LOG10},
            ),
            ({}, {overridee_id: -2.0}, {}, {overridee_id: LIN}),
            # scaled fixedOverrideLog10:
            ({}, {overridee_id: 3.0}, {}, {overridee_id: LOG10}),
            ({}, {overridee_id: 10.0}, {}, {overridee_id: LIN}),
        ]

        assert actual == expected

        # Add preeq condition

        measurement_df[PREEQUILIBRATION_CONDITION_ID] = [
            "condition1",
            "condition1",
            "condition3",
            "condition3",
        ]
        actual = petab.get_optimization_to_simulation_parameter_mapping(
            measurement_df=measurement_df,
            condition_df=condition_df,
            parameter_df=parameter_df,
            model=model,
        )

        expected = [
            (
                {overridee_id: "dynamicOverrideLog10"},
                {overridee_id: "dynamicOverrideLog10"},
                {overridee_id: LOG10},
                {overridee_id: LOG10},
            ),
            (
                {overridee_id: "dynamicOverrideLog10"},
                {overridee_id: -2.0},
                {overridee_id: LOG10},
                {overridee_id: LIN},
            ),
            # not rescaled:
            (
                {overridee_id: 1000.0},
                {overridee_id: 1000.0},
                {overridee_id: LIN},
                {overridee_id: LIN},
            ),
            (
                {overridee_id: 1000.0},
                {overridee_id: 10.0},
                {overridee_id: LIN},
                {overridee_id: LIN},
            ),
        ]

        assert actual == expected


def test_fill_in_nominal_values():
    parameter_df = pd.DataFrame(
        data={
            PARAMETER_ID: ["estimated", "not_estimated"],
            NOMINAL_VALUE: [0.0, 2.0],
            ESTIMATE: [1, 0],
        }
    )
    parameter_df = parameter_df.set_index([PARAMETER_ID])

    par_mapping = {"estimated": "estimated", "not_estimated": "not_estimated"}
    scale_mapping = {"estimated": LIN, "not_estimated": LIN}
    _apply_parameter_table(par_mapping, scale_mapping, parameter_df)

    expected_par = {"estimated": "estimated", "not_estimated": 2.0}
    expected_scale = {"estimated": LIN, "not_estimated": LIN}

    assert expected_par == par_mapping
    assert expected_scale == scale_mapping


def test_parameter_table_replaces_initial_assignment():
    """A parameter table entry replaces a model parameter's initial
    assignment, also if the assignment is not numeric."""
    problem = petab.Problem(
        model=SbmlModel.from_antimony(
            """
            k_base = 1.5
            k_derived = k_base + 1
            k_other = k_base + 2
            k_cond = 3
            x = 1
            x' = -(k_derived + k_other + k_cond) * x
            """
        )
    )
    problem.add_condition("c1", k_cond="k_derived")
    problem.add_observable("obs", "x", noise_formula="noiseParameter1_obs")
    problem.add_measurement(
        "obs", "c1", 1.0, 0.5, noise_parameters=["k_derived"]
    )
    problem.add_parameter(
        "k_base", nominal_value=1.5, scale=LIN, lb=0.1, ub=100
    )
    # the nominal value differs from the initial assignment (2.5)
    problem.add_parameter(
        "k_derived", nominal_value=7.0, scale=LOG10, lb=0.1, ub=100
    )

    # k_derived estimated
    ((_, par_map, _, scale_map),) = (
        problem.get_optimization_to_simulation_parameter_mapping()
    )
    assert par_map["k_derived"] == "k_derived"
    assert scale_map["k_derived"] == LOG10
    # condition and measurement table references resolve to the same value
    assert par_map["k_cond"] == "k_derived"
    assert par_map["noiseParameter1_obs"] == "k_derived"
    # not listed in the parameter table: the initial assignment applies
    assert "k_other" not in par_map

    # k_derived fixed
    problem.parameter_df.loc["k_derived", ESTIMATE] = 0
    for scaled, expected in ((False, 7.0), (True, np.log10(7.0))):
        ((_, par_map, _, _),) = (
            problem.get_optimization_to_simulation_parameter_mapping(
                scaled_parameters=scaled
            )
        )
        assert par_map["k_derived"] == expected
        assert par_map["k_cond"] == expected
        assert par_map["noiseParameter1_obs"] == expected
        assert "k_other" not in par_map

    # same for the single-condition mapping
    kwargs = {
        "condition_id": "c1",
        "is_preeq": False,
        "cur_measurement_df": problem.measurement_df,
        "parameter_df": problem.parameter_df,
        "model": problem.model,
        "condition_df": problem.condition_df,
    }
    par_map, _ = petab.get_parameter_mapping_for_condition(**kwargs)
    assert par_map["k_derived"] == 7.0
    assert par_map["k_cond"] == 7.0
    assert par_map["noiseParameter1_obs"] == 7.0
    assert "k_other" not in par_map

    # precomputed simulation parameters must include listed parameters
    with pytest.raises(ValueError, match="k_derived"):
        petab.get_parameter_mapping_for_condition(
            **kwargs,
            simulation_parameters=dict(
                problem.model.get_free_parameter_ids_with_values()
            ),
        )


def test_nan_in_condition_table_uses_initial_assignment():
    """NaN in the condition table maps a parameter to its model value,
    taking initial assignments into account."""
    model = SbmlModel.from_antimony(
        """
        k_base = 1.5
        k_derived = k_base + 1
        k_num = 2 * 3
        k_plain = 4
        x = 1
        x' = -(k_derived + k_num + k_plain) * x
        """
    )
    # stale `value` attributes must not be used
    model.sbml_model.getParameter("k_derived").setValue(98)
    model.sbml_model.getParameter("k_num").setValue(99)
    problem = petab.Problem(model=model)
    problem.add_condition("c1", k_derived=np.nan, k_num=np.nan, k_plain=np.nan)
    problem.add_condition("c2", k_derived=1.0, k_num=2.0, k_plain=3.0)
    problem.add_observable("obs", "x", noise_formula="1")
    problem.add_measurement("obs", "c1", 1.0, 0.5)
    problem.add_measurement("obs", "c2", 1.0, 0.5)
    problem.add_parameter(
        "k_base", nominal_value=1.5, scale=LIN, lb=0.1, ub=10
    )

    (_, par_map_c1, _, _), (_, par_map_c2, _, _) = (
        problem.get_optimization_to_simulation_parameter_mapping()
    )
    # numeric initial assignment
    assert par_map_c1["k_num"] == 6.0
    # no initial assignment
    assert par_map_c1["k_plain"] == 4.0
    # non-numeric initial assignment: unmapped, so the assignment applies
    assert "k_derived" not in par_map_c1
    # non-NaN values are applied
    assert par_map_c2["k_derived"] == 1.0
    assert par_map_c2["k_num"] == 2.0
    assert par_map_c2["k_plain"] == 3.0

    _, sbml_model = petab.sbml.get_model_for_condition(problem, "c1")
    assert sbml_model.getInitialAssignmentBySymbol("k_derived") is not None
    assert sbml_model.getParameter("k_num").getValue() == 6.0
    assert sbml_model.getParameter("k_plain").getValue() == 4.0

    # without parameter table
    problem_no_par = petab.Problem(
        model=problem.model,
        condition_df=problem.condition_df,
        observable_df=problem.observable_df,
        measurement_df=problem.measurement_df,
    )
    _, sbml_model = petab.sbml.get_model_for_condition(problem_no_par, "c1")
    assert sbml_model.getInitialAssignmentBySymbol("k_derived") is not None
    assert sbml_model.getParameter("k_num").getValue() == 6.0

    # NaN for simulation of a parameter with a non-numeric initial
    #  assignment, but a value for preequilibration
    problem.measurement_df[PREEQUILIBRATION_CONDITION_ID] = ["c2", ""]
    with pytest.raises(
        ValueError, match="`k_derived` is mapped to `1.0` for preeq"
    ):
        problem.get_optimization_to_simulation_parameter_mapping()
    # ... and vice versa
    problem.measurement_df[PREEQUILIBRATION_CONDITION_ID] = ["", "c1"]
    with pytest.raises(
        ValueError, match="`k_derived` is mapped to `1.0` for simulation"
    ):
        problem.get_optimization_to_simulation_parameter_mapping()
    # same value (here: unmapped) for both is fine
    problem.measurement_df[PREEQUILIBRATION_CONDITION_ID] = ["c1", ""]
    problem.get_optimization_to_simulation_parameter_mapping()
