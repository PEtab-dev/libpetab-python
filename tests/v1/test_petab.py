import copy
import pickle
import tempfile
from io import StringIO
from math import nan
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from yaml import safe_load

import petab.v1 as petab
from petab.v1 import Problem
from petab.v1.C import *
from petab.v1.models.sbml_model import SbmlModel


@pytest.fixture
def condition_df_2_conditions():
    condition_df = pd.DataFrame(
        data={
            "conditionId": ["condition1", "condition2"],
            "conditionName": ["", "Condition 2"],
            "fixedParameter1": [1.0, 2.0],
        }
    )
    condition_df = condition_df.set_index("conditionId")
    condition_df.fixedParameter1 = condition_df.fixedParameter1.astype(
        "object"
    )
    return condition_df


@pytest.fixture
def petab_problem():
    """Test petab problem."""
    # create test model
    ant_model = "fixedParameter1=0.0; observable_1=0.0"
    model = SbmlModel.from_antimony(ant_model)

    petab_problem = petab.Problem()
    petab_problem.add_measurement(
        obs_id="obs1",
        sim_cond_id="condition1",
        time=1.0,
        measurement=0.1,
        noise_parameters=["p3", "p4"],
    )
    petab_problem.add_measurement(
        obs_id="obs2",
        sim_cond_id="condition2",
        time=1.0,
        measurement=0.2,
        observable_parameters=["p1", "p2"],
        noise_parameters=["p5"],
    )

    petab_problem.add_condition("condition1", fixedParameter1=1.0)
    petab_problem.add_condition(
        "condition2", fixedParameter1=2.0, name="Condition 2"
    )

    petab_problem.add_parameter("dynamicParameter1", estimate=1)
    petab_problem.add_parameter("dynamicParameter2", estimate=0, name="...")

    petab_problem.add_observable(
        "obs1",
        formula="observable_1 * observableParameter1_obs1",
        noise_formula="0.1 * observable_1 * observableParameter1_obs1",
        name="julius",
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        sbml_file_name = Path(temp_dir, "model.xml")
        model.to_file(sbml_file_name)

        measurement_file_name = Path(temp_dir, "measurements.tsv")
        petab.write_measurement_df(
            petab_problem.measurement_df, measurement_file_name
        )

        condition_file_name = Path(temp_dir, "conditions.tsv")
        petab.write_condition_df(
            petab_problem.condition_df, condition_file_name
        )

        parameter_file_name = Path(temp_dir, "parameters.tsv")
        petab.write_parameter_df(
            petab_problem.parameter_df, parameter_file_name
        )

        observable_file_name = Path(temp_dir, "observables.tsv")
        petab.write_observable_df(
            petab_problem.observable_df, observable_file_name
        )

        petab_problem = petab.Problem(
            model=SbmlModel.from_file(sbml_file_name),
            measurement_df=petab.get_measurement_df(measurement_file_name),
            condition_df=petab.get_condition_df(condition_file_name),
            parameter_df=petab.get_parameter_df(parameter_file_name),
            observable_df=petab.get_observable_df(observable_file_name),
        )
        assert petab_problem.n_measurements == 2
        assert petab_problem.n_estimated == 1
        assert petab_problem.n_priors == 0

        yield petab_problem


@pytest.fixture
def fujita_model_scaling():
    path = Path(__file__).parents[2] / "doc" / "example" / "example_Fujita"

    sbml_file = path / "Fujita_model.xml"
    condition_file = path / "Fujita_experimentalCondition.tsv"
    measurement_file = path / "Fujita_measurementData.tsv"
    parameter_file = path / "Fujita_parameters_scaling.tsv"

    return petab.Problem(
        model=SbmlModel.from_file(sbml_file),
        condition_df=petab.get_condition_df(condition_file),
        measurement_df=petab.get_measurement_df(measurement_file),
        parameter_df=petab.get_parameter_df(parameter_file),
    )


def test_split_parameter_replacement_list():
    assert petab.split_parameter_replacement_list("") == []
    assert petab.split_parameter_replacement_list("param1") == ["param1"]
    assert petab.split_parameter_replacement_list("param1;param2") == [
        "param1",
        "param2",
    ]
    assert petab.split_parameter_replacement_list("1.0") == [1.0]
    assert petab.split_parameter_replacement_list("1.0;2.0") == [1.0, 2.0]
    assert petab.split_parameter_replacement_list("param1;2.2") == [
        "param1",
        2.2,
    ]
    assert petab.split_parameter_replacement_list(np.nan) == []
    assert petab.split_parameter_replacement_list(1.5) == [1.5]
    assert petab.split_parameter_replacement_list(None) == []

    with pytest.raises(ValueError):
        assert petab.split_parameter_replacement_list("1.0;")

    with pytest.raises(ValueError):
        assert petab.split_parameter_replacement_list(";1.0")


def test_get_measurement_parameter_ids():
    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_PARAMETERS: ["", "p1;p2"],
            NOISE_PARAMETERS: ["p3;p4", "p5"],
        }
    )
    expected = ["p1", "p2", "p3", "p4", "p5"]
    assert petab.get_measurement_parameter_ids(measurement_df) == expected

    # numbers are not IDs; override columns are optional
    measurement_df = pd.DataFrame(
        data={OBSERVABLE_PARAMETERS: ["1.0;p1", 2.0, np.nan, "p1"]}
    )
    assert petab.get_measurement_parameter_ids(measurement_df) == ["p1"]
    assert petab.get_measurement_parameter_ids(pd.DataFrame()) == []


def test_serialization(petab_problem):
    # serialize and back
    problem_recreated = pickle.loads(pickle.dumps(petab_problem))  # noqa: S301

    assert problem_recreated.measurement_df.equals(
        petab_problem.measurement_df
    )

    assert problem_recreated.parameter_df.equals(petab_problem.parameter_df)

    assert problem_recreated.condition_df.equals(petab_problem.condition_df)

    # Can't test for equality directly, testing for number of parameters
    #  should do the job here
    assert len(problem_recreated.sbml_model.getListOfParameters()) == len(
        petab_problem.sbml_model.getListOfParameters()
    )


def test_get_priors_from_df():
    """Check petab.get_priors_from_df."""
    parameter_df = pd.DataFrame(
        {
            PARAMETER_ID: ["p1", "p2", "p3", "p4", "p5"],
            PARAMETER_SCALE: [LOG10, LOG10, LOG10, LOG10, LOG10],
            LOWER_BOUND: [1e-8, 1e-9, 1e-10, 1e-11, 1e-5],
            UPPER_BOUND: [1e8, 1e9, 1e10, 1e11, 1e5],
            ESTIMATE: [1, 1, 1, 1, 0],
            INITIALIZATION_PRIOR_TYPE: ["", "", UNIFORM, NORMAL, ""],
            INITIALIZATION_PRIOR_PARAMETERS: [
                "",
                "-5;5",
                "1e-5;1e5",
                "0;1",
                "",
            ],
        }
    )
    parameter_df = petab.get_parameter_df(parameter_df)

    prior_list = petab.get_priors_from_df(parameter_df, mode=INITIALIZATION)

    # only give values for estimated parameters
    assert len(prior_list) == 4

    # correct types
    types = [entry[0] for entry in prior_list]
    assert types == [
        PARAMETER_SCALE_UNIFORM,
        PARAMETER_SCALE_UNIFORM,
        UNIFORM,
        NORMAL,
    ]

    # correct scales
    scales = [entry[2] for entry in prior_list]
    assert scales == [LOG10] * 4

    # correct bounds
    bounds = [entry[3] for entry in prior_list]
    assert (
        bounds
        == list(
            zip(
                parameter_df[LOWER_BOUND],
                parameter_df[UPPER_BOUND],
                strict=True,
            )
        )[:4]
    )

    # give correct value for empty
    prior_pars = [entry[1] for entry in prior_list]
    assert prior_pars[0] == (-8, 8)
    assert prior_pars[1] == (-5, 5)
    assert prior_pars[2] == (1e-5, 1e5)

    # check subsetting / reordering works
    prior_list_subset = petab.get_priors_from_df(
        parameter_df, mode=INITIALIZATION, parameter_ids=["p2", "p1"]
    )
    assert len(prior_list_subset) == 2
    assert prior_list_subset == [prior_list[1], prior_list[0]]

    with pytest.raises(KeyError, match="Parameter table does not contain"):
        petab.get_priors_from_df(
            parameter_df, mode=INITIALIZATION, parameter_ids=["non_existent"]
        )


def test_startpoint_sampling(fujita_model_scaling):
    n_starts = 10
    startpoints = fujita_model_scaling.sample_parameter_startpoints(n_starts)
    assert (np.isfinite(startpoints)).all
    assert startpoints.shape == (n_starts, 19)
    for sp in startpoints:
        assert np.log10(31.62) <= sp[0] <= np.log10(316.23)
        assert -3 <= sp[1] <= 3


def test_startpoint_sampling_dict(fujita_model_scaling):
    n_starts = 10
    startpoints = fujita_model_scaling.sample_parameter_startpoints_dict(
        n_starts
    )
    assert len(startpoints) == n_starts
    for startpoint in startpoints:
        assert set(startpoint.keys()) == set(fujita_model_scaling.x_free_ids)


def test_create_parameter_df(
    condition_df_2_conditions,
):  # pylint: disable=W0621
    """Test petab.create_parameter_df."""
    ant_model = """
    species x1 = 1.0
    fixedParameter1 = 2.0
    p0 = 3.0
    # Add assignment rule target which should be ignored
    assignment_target = 0.0
    assignment_target := 1.0
    """
    model = SbmlModel.from_antimony(ant_model)

    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs2"],
            OBSERVABLE_FORMULA: ["x1", "2*x1"],
        }
    ).set_index(OBSERVABLE_ID)

    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs2"],
            OBSERVABLE_PARAMETERS: ["", "p1;p2"],
            NOISE_PARAMETERS: ["p3;p4", "p5"],
        }
    )

    # first model parameters, then row by row noise and sigma overrides
    expected = ["p3", "p4", "p1", "p2", "p5"]

    parameter_df = petab.create_parameter_df(
        model=model,
        condition_df=condition_df_2_conditions,
        observable_df=observable_df,
        measurement_df=measurement_df,
    )
    assert parameter_df.index.values.tolist() == expected

    # test with condition parameter override:
    condition_df_2_conditions.loc["condition2", "fixedParameter1"] = (
        "overrider"
    )
    expected = ["p3", "p4", "p1", "p2", "p5", "overrider"]

    parameter_df = petab.create_parameter_df(
        model=model,
        condition_df=condition_df_2_conditions,
        observable_df=observable_df,
        measurement_df=measurement_df,
    )
    actual = parameter_df.index.values.tolist()
    assert actual == expected

    # test with optional parameters
    expected = ["p0", "p3", "p4", "p1", "p2", "p5", "overrider"]

    parameter_df = petab.create_parameter_df(
        model=model,
        condition_df=condition_df_2_conditions,
        observable_df=observable_df,
        measurement_df=measurement_df,
        include_optional=True,
    )
    actual = parameter_df.index.values.tolist()
    assert actual == expected
    assert parameter_df.loc["p0", NOMINAL_VALUE] == 3.0


def test_create_parameter_df_initial_assignments():
    """Test petab.create_parameter_df with initial assignment targets."""
    problem = Problem(
        model=SbmlModel.from_antimony(
            """
            function f(x)
                2 * x
            end
            unit foo = mole
            k_base = 1.5
            k_derived = k_base + 1
            k_num = 2 * 3
            k_log = log(2, 8)
            k_units = 3 foo * 2
            k_fun = f(2)
            # syntactically not closed-form
            k_zero = k_base - k_base
            k_override = k_base * 2
            k_override_num = 2 * 4
            k_time = time
            k_nan = sqrt(-1)
            k_fun_unused = f(3)
            k_cond = 1
            conc = 1
            conc' = -k_derived * conc
            """
        )
    )
    # all k_* but k_base and k_cond are initial assignment targets
    assert problem.model.sbml_model.getNumInitialAssignments() == 11

    # condition table reference to a non-closed-form IA target
    problem.add_condition("c1", k_cond="k_fun")
    problem.add_observable(
        "obs",
        "observableParameter1_obs * observableParameter2_obs * conc",
        noise_formula="noiseParameter1_obs",
    )
    problem.add_measurement(
        "obs",
        "c1",
        1.0,
        0.5,
        observable_parameters=["k_zero", "k_override_num"],
        noise_parameters=["k_override"],
    )
    problem.add_measurement(
        "obs", "c1", 2.0, 0.4, observable_parameters=[1, 2]
    )
    parameter_df = problem.create_parameter_df(include_optional=True)
    # targets of non-closed-form initial assignments are omitted
    #  (k_derived, k_time, k_nan, k_fun_unused), unless referenced in the
    #  measurement or condition table (k_fun, k_zero, k_override);
    #  k_cond is a condition table column
    assert parameter_df.index.tolist() == [
        "k_base",
        "k_num",
        "k_log",
        "k_units",
        "k_fun",
        "k_zero",
        "k_override",
        "k_override_num",
    ]
    assert parameter_df.loc["k_base", NOMINAL_VALUE] == 1.5
    assert parameter_df.loc["k_override_num", NOMINAL_VALUE] == 8.0
    # closed-form initial assignments are evaluated
    assert parameter_df.loc["k_num", NOMINAL_VALUE] == 6.0
    # (libsbml's evaluator would give log10(8), sbmlteam/libsbml#524)
    assert parameter_df.loc["k_log", NOMINAL_VALUE] == pytest.approx(3)
    assert parameter_df.loc["k_units", NOMINAL_VALUE] == 6.0
    # not closed-form: no nominal value from the initial assignment
    assert np.isnan(parameter_df.loc["k_fun", NOMINAL_VALUE])

    # required parameters only
    parameter_df = problem.create_parameter_df()
    assert parameter_df.index.tolist() == [
        "k_zero",
        "k_override_num",
        "k_override",
    ]
    assert parameter_df.loc["k_override_num", NOMINAL_VALUE] == 8.0
    # not closed-form: the nominal value falls back to the SBML `value`
    #  attribute (unset here), not the initial assignment
    assert np.isnan(parameter_df.loc["k_override", NOMINAL_VALUE])


def test_flatten_timepoint_specific_output_overrides():
    """Test flatten_timepoint_specific_output_overrides"""
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs2"],
            OBSERVABLE_FORMULA: [
                "observableParameter1_obs1 + observableParameter2_obs1",
                "x",
            ],
            NOISE_FORMULA: [
                (
                    "(observableParameter1_obs1 + observableParameter2_obs1)"
                    " * noiseParameter1_obs1"
                ),
                1,
            ],
        }
    )
    observable_df = observable_df.set_index(OBSERVABLE_ID)

    # new observable IDs
    #  (obs${i_obs}_${i_obsParOverride}_${i_noiseParOverride}_${i_condition})
    obs1_1_1_1 = "obs1__obsParOverride1_1_0__noiseParOverride1__condition1"
    obs1_2_1_1 = "obs1__obsParOverride2_1_0__noiseParOverride1__condition1"
    obs1_2_2_1 = "obs1__obsParOverride2_1_0__noiseParOverride2__condition1"
    observable_df_expected = pd.DataFrame(
        data={
            OBSERVABLE_ID: [
                obs1_1_1_1,
                obs1_2_1_1,
                obs1_2_2_1,
                "obs2__condition1",
            ],
            OBSERVABLE_FORMULA: [
                (
                    f"observableParameter1_{obs1_1_1_1}"
                    f" + observableParameter2_{obs1_1_1_1}"
                ),
                (
                    f"observableParameter1_{obs1_2_1_1}"
                    f" + observableParameter2_{obs1_2_1_1}"
                ),
                (
                    f"observableParameter1_{obs1_2_2_1}"
                    f" + observableParameter2_{obs1_2_2_1}"
                ),
                "x",
            ],
            NOISE_FORMULA: [
                (
                    f"(observableParameter1_{obs1_1_1_1}"
                    f" + observableParameter2_{obs1_1_1_1})"
                    f" * noiseParameter1_{obs1_1_1_1}"
                ),
                (
                    f"(observableParameter1_{obs1_2_1_1}"
                    f" + observableParameter2_{obs1_2_1_1})"
                    f" * noiseParameter1_{obs1_2_1_1}"
                ),
                (
                    f"(observableParameter1_{obs1_2_2_1}"
                    f" + observableParameter2_{obs1_2_2_1})"
                    f" * noiseParameter1_{obs1_2_2_1}"
                ),
                1,
            ],
        }
    )
    observable_df_expected = observable_df_expected.set_index(OBSERVABLE_ID)

    # Measurement table with timepoint-specific overrides
    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs1", "obs1", "obs1", "obs2"],
            SIMULATION_CONDITION_ID: [
                "condition1",
                "condition1",
                "condition1",
                "condition1",
                "condition1",
            ],
            PREEQUILIBRATION_CONDITION_ID: ["", "", "", "", ""],
            TIME: [1.0, 1.0, 2.0, 2.0, 3.0],
            MEASUREMENT: [0.1] * 5,
            OBSERVABLE_PARAMETERS: [
                "obsParOverride1;1.0",
                "obsParOverride2;1.0",
                "obsParOverride2;1.0",
                "obsParOverride2;1.0",
                "",
            ],
            NOISE_PARAMETERS: [
                "noiseParOverride1",
                "noiseParOverride1",
                "noiseParOverride2",
                "noiseParOverride2",
                "",
            ],
        }
    )

    measurement_df_expected = pd.DataFrame(
        data={
            OBSERVABLE_ID: [
                obs1_1_1_1,
                obs1_2_1_1,
                obs1_2_2_1,
                obs1_2_2_1,
                "obs2__condition1",
            ],
            SIMULATION_CONDITION_ID: [
                "condition1",
                "condition1",
                "condition1",
                "condition1",
                "condition1",
            ],
            PREEQUILIBRATION_CONDITION_ID: ["", "", "", "", ""],
            TIME: [1.0, 1.0, 2.0, 2.0, 3.0],
            MEASUREMENT: [0.1] * 5,
            OBSERVABLE_PARAMETERS: [
                "obsParOverride1;1.0",
                "obsParOverride2;1.0",
                "obsParOverride2;1.0",
                "obsParOverride2;1.0",
                "",
            ],
            NOISE_PARAMETERS: [
                "noiseParOverride1",
                "noiseParOverride1",
                "noiseParOverride2",
                "noiseParOverride2",
                "",
            ],
        }
    )

    problem = petab.Problem(
        measurement_df=measurement_df, observable_df=observable_df
    )

    assert petab.lint_problem(problem) is False

    # Ensure having timepoint-specific overrides
    assert (
        petab.lint.measurement_table_has_timepoint_specific_mappings(
            measurement_df
        )
        is True
    )

    petab.flatten_timepoint_specific_output_overrides(problem)

    # Timepoint-specific overrides should be gone now
    assert (
        petab.lint.measurement_table_has_timepoint_specific_mappings(
            problem.measurement_df
        )
        is False
    )

    pd.testing.assert_frame_equal(
        problem.observable_df, observable_df_expected, check_dtype=False
    )
    pd.testing.assert_frame_equal(
        problem.measurement_df, measurement_df_expected
    )

    assert petab.lint_problem(problem) is False

    simulation_df = copy.deepcopy(problem.measurement_df)
    simulation_df.rename(columns={MEASUREMENT: SIMULATION})
    unflattened_problem = petab.Problem(
        measurement_df=measurement_df,
        observable_df=observable_df,
    )
    unflattened_simulation_df = petab.core.unflatten_simulation_df(
        simulation_df=simulation_df,
        petab_problem=unflattened_problem,
    )
    # The unflattened simulation dataframe has the original observable IDs.
    assert (
        unflattened_simulation_df[OBSERVABLE_ID] == ["obs1"] * 4 + ["obs2"]
    ).all()


def test_flatten_timepoint_specific_output_overrides_special_cases():
    """Test flatten_timepoint_specific_output_overrides
    for special cases:
    * no preequilibration
    * no observable parameters
    """
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1"],
            OBSERVABLE_FORMULA: ["species1"],
            NOISE_FORMULA: ["noiseParameter1_obs1"],
        }
    )
    observable_df = observable_df.set_index(OBSERVABLE_ID)

    observable_df_expected = pd.DataFrame(
        data={
            OBSERVABLE_ID: [
                "obs1__noiseParOverride1__condition1",
                "obs1__noiseParOverride2__condition1",
            ],
            OBSERVABLE_FORMULA: ["species1", "species1"],
            NOISE_FORMULA: [
                "noiseParameter1_obs1__noiseParOverride1__condition1",
                "noiseParameter1_obs1__noiseParOverride2__condition1",
            ],
        }
    )
    observable_df_expected = observable_df_expected.set_index(OBSERVABLE_ID)

    # Measurement table with timepoint-specific overrides
    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs1", "obs1", "obs1"],
            SIMULATION_CONDITION_ID: [
                "condition1",
                "condition1",
                "condition1",
                "condition1",
            ],
            TIME: [1.0, 1.0, 2.0, 2.0],
            MEASUREMENT: [0.1] * 4,
            NOISE_PARAMETERS: [
                "noiseParOverride1",
                "noiseParOverride1",
                "noiseParOverride2",
                "noiseParOverride2",
            ],
        }
    )

    measurement_df_expected = pd.DataFrame(
        data={
            OBSERVABLE_ID: [
                "obs1__noiseParOverride1__condition1",
                "obs1__noiseParOverride1__condition1",
                "obs1__noiseParOverride2__condition1",
                "obs1__noiseParOverride2__condition1",
            ],
            SIMULATION_CONDITION_ID: [
                "condition1",
                "condition1",
                "condition1",
                "condition1",
            ],
            TIME: [1.0, 1.0, 2.0, 2.0],
            MEASUREMENT: [0.1] * 4,
            NOISE_PARAMETERS: [
                "noiseParOverride1",
                "noiseParOverride1",
                "noiseParOverride2",
                "noiseParOverride2",
            ],
        }
    )

    problem = petab.Problem(
        measurement_df=measurement_df, observable_df=observable_df
    )

    assert petab.lint_problem(problem) is False

    # Ensure having timepoint-specific overrides
    assert (
        petab.lint.measurement_table_has_timepoint_specific_mappings(
            measurement_df
        )
        is True
    )

    petab.flatten_timepoint_specific_output_overrides(problem)

    # Timepoint-specific overrides should be gone now
    assert (
        petab.lint.measurement_table_has_timepoint_specific_mappings(
            problem.measurement_df
        )
        is False
    )

    pd.testing.assert_frame_equal(
        problem.observable_df, observable_df_expected
    )
    pd.testing.assert_frame_equal(
        problem.measurement_df, measurement_df_expected
    )

    assert petab.lint_problem(problem) is False


def test_concat_measurements():
    a = pd.DataFrame({MEASUREMENT: [1.0]})
    b = pd.DataFrame({TIME: [1.0]})

    with tempfile.TemporaryDirectory() as temp_dir:
        filename_a = Path(temp_dir) / "measurements.tsv"
        petab.write_measurement_df(a, filename_a)

        expected = pd.DataFrame({MEASUREMENT: [1.0, nan], TIME: [nan, 1.0]})

        assert expected.equals(
            petab.concat_tables([a, b], petab.measurements.get_measurement_df)
        )

        assert expected.equals(
            petab.concat_tables(
                [filename_a, b], petab.measurements.get_measurement_df
            )
        )


def test_concat_condition_df():
    df1 = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1", "condition2"],
            "par1": [1.1, 1.2],
            "par2": [2.1, 2.2],
            "par3": [3.1, 3.2],
        }
    ).set_index(CONDITION_ID)

    assert df1.equals(petab.concat_tables(df1, petab.get_condition_df))

    df2 = pd.DataFrame(
        data={
            CONDITION_ID: ["condition3"],
            "par1": [1.3],
            "par2": [2.3],
        }
    ).set_index(CONDITION_ID)

    df_expected = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1", "condition2", "condition3"],
            "par1": [1.1, 1.2, 1.3],
            "par2": [2.1, 2.2, 2.3],
            "par3": [3.1, 3.2, np.nan],
        }
    ).set_index(CONDITION_ID)
    assert df_expected.equals(
        petab.concat_tables((df1, df2), petab.get_condition_df)
    )


def test_get_observable_ids(petab_problem):  # pylint: disable=W0621
    """Test if observable ids functions returns correct value."""
    assert set(petab_problem.get_observable_ids()) == {"obs1"}


def test_parameter_properties(petab_problem):  # pylint: disable=W0621
    """
    Test the petab.Problem functions to get parameter values.
    """
    petab_problem = copy.deepcopy(petab_problem)
    petab_problem.parameter_df = pd.DataFrame(
        data={
            PARAMETER_ID: ["par1", "par2", "par3"],
            LOWER_BOUND: [0, 0.1, 0.1],
            UPPER_BOUND: [100, 100, 200],
            PARAMETER_SCALE: ["lin", "log", "log10"],
            NOMINAL_VALUE: [7, 8, 9],
            ESTIMATE: [1, 1, 0],
        }
    ).set_index(PARAMETER_ID)
    assert petab_problem.x_ids == ["par1", "par2", "par3"]
    assert petab_problem.x_free_ids == ["par1", "par2"]
    assert petab_problem.x_fixed_ids == ["par3"]
    assert petab_problem.lb == [0, 0.1, 0.1]
    assert petab_problem.lb_scaled == [0, np.log(0.1), np.log10(0.1)]
    assert petab_problem.get_lb(fixed=False, scaled=True) == [0, np.log(0.1)]
    assert petab_problem.ub == [100, 100, 200]
    assert petab_problem.ub_scaled == [100, np.log(100), np.log10(200)]
    assert petab_problem.get_ub(fixed=False, scaled=True) == [100, np.log(100)]
    assert petab_problem.x_nominal == [7, 8, 9]
    assert petab_problem.x_nominal_scaled == [7, np.log(8), np.log10(9)]
    assert petab_problem.x_nominal_free == [7, 8]
    assert petab_problem.x_nominal_fixed == [9]
    assert petab_problem.x_nominal_free_scaled == [7, np.log(8)]
    assert petab_problem.x_nominal_fixed_scaled == [np.log10(9)]

    # Check that a missing nominalValues column is handled correctly
    del petab_problem.parameter_df[NOMINAL_VALUE]
    assert len(petab_problem.x_nominal) == 3
    assert np.isnan(petab_problem.x_nominal).all()


def test_to_float_if_float():
    to_float_if_float = petab.core.to_float_if_float

    assert to_float_if_float(1) == 1.0
    assert to_float_if_float("1") == 1.0
    assert to_float_if_float("-1.0") == -1.0
    assert to_float_if_float("1e1") == 10.0
    assert to_float_if_float("abc") == "abc"
    assert to_float_if_float([]) == []


def test_to_files(petab_problem):  # pylint: disable=W0621
    """Test problem.to_files."""
    with tempfile.TemporaryDirectory() as outdir:
        # create target files
        sbml_file = Path(outdir, "model.xml")
        condition_file = Path(outdir, "conditions.tsv")
        measurement_file = Path(outdir, "measurements.tsv")
        parameter_file = Path(outdir, "parameters.tsv")
        observable_file = Path(outdir, "observables.tsv")

        # write contents to files
        petab_problem.to_files(
            model_file=sbml_file,
            condition_file=condition_file,
            measurement_file=measurement_file,
            parameter_file=parameter_file,
            visualization_file=None,
            observable_file=observable_file,
            yaml_file=None,
        )

        # exemplarily load some
        parameter_df = petab.get_parameter_df(parameter_file)
        same_nans = parameter_df.isna() == petab_problem.parameter_df.isna()
        assert (
            ((parameter_df == petab_problem.parameter_df) | same_nans)
            .all()
            .all()
        )


def test_composite_problem_from_yaml(petab_problem, tmp_path):
    """Test loading a CompositeProblem from a YAML file."""
    petab_problem.to_files(
        model_file=tmp_path / "model.xml",
        condition_file=tmp_path / "conditions.tsv",
        measurement_file=tmp_path / "measurements.tsv",
        parameter_file=tmp_path / "parameters.tsv",
        observable_file=tmp_path / "observables.tsv",
    )
    yaml_config = {
        FORMAT_VERSION: 1,
        PARAMETER_FILE: "parameters.tsv",
        PROBLEMS: [
            {
                SBML_FILES: ["model.xml"],
                CONDITION_FILES: ["conditions.tsv"],
                MEASUREMENT_FILES: ["measurements.tsv"],
                OBSERVABLE_FILES: ["observables.tsv"],
                VISUALIZATION_FILES: [],
            }
        ],
    }
    yaml_file = tmp_path / "problem.yaml"
    petab.write_yaml(yaml_config, yaml_file)

    composite_problem = petab.CompositeProblem.from_yaml(str(yaml_file))

    assert len(composite_problem.problems) == 1
    problem = composite_problem.problems[0]
    assert isinstance(problem.model, SbmlModel)
    assert list(problem.model.get_parameter_ids())
    assert not problem.measurement_df.empty
    assert not composite_problem.parameter_df.empty


def test_load_remote():
    """Test loading remote files"""
    yaml_url = (
        "https://cdn.jsdelivr.net/gh/PEtab-dev/petab_test_suite"
        "@main/petabtests/cases/v1.0.0/sbml/0001/_0001.yaml"
    )
    petab_problem = petab.Problem.from_yaml(yaml_url)

    assert petab_problem.sbml_model is not None
    assert (
        petab_problem.measurement_df is not None
        and not petab_problem.measurement_df.empty
    )


def test_problem_from_yaml_v1_empty():
    """Test loading PEtab version 1 yaml without any files"""
    yaml_config = """
    format_version: 1
    parameter_file:
    problems:
    - condition_files: []
      measurement_files: []
      observable_files: []
      sbml_files: []
    """
    yaml_config = safe_load(StringIO(yaml_config))
    petab.Problem.from_yaml(yaml_config)


@pytest.mark.parametrize(
    "yaml_config",
    [
        """
        format_version: 1
        parameter_file:
        """,
        """
        format_version: 1
        parameter_file:
        problems: []
        """,
    ],
)
def test_problem_from_yaml_v1_empty_problems(yaml_config):
    """Test loading PEtab version 1 yaml with a missing or empty
    `problems` section raises a helpful error instead of a raw
    KeyError/IndexError"""
    yaml_config = safe_load(StringIO(yaml_config))
    with pytest.raises(ValueError, match="problems"):
        petab.Problem.from_yaml(yaml_config)


def test_problem_from_yaml_v2_raises():
    """Test that PEtab 2.x YAML files are rejected."""
    yaml_config = {
        "format_version": "2.0.0",
        "parameter_files": [],
        "model_files": {},
        "observable_files": [],
        "measurement_files": [],
    }
    with pytest.raises(ValueError, match="petab.v2.Problem.from_yaml"):
        petab.Problem.from_yaml(yaml_config)


@pytest.mark.parametrize("key", ["extensions", "mapping_files"])
def test_problem_from_yaml_v1_unsupported_keys(key):
    """Test that PEtab 1.x YAML files with PEtab 2.x keys are rejected
    instead of silently ignoring those keys."""
    yaml_config = {
        "format_version": 1,
        "parameter_file": None,
        "problems": [
            {
                "condition_files": [],
                "measurement_files": [],
                "observable_files": [],
                "sbml_files": [],
            }
        ],
    }
    if key == "extensions":
        yaml_config["extensions"] = {"some_extension": {}}
    else:
        yaml_config["problems"][0]["mapping_files"] = ["mapping.tsv"]
    with pytest.raises(ValueError, match=f"does not support {key}"):
        petab.Problem.from_yaml(yaml_config)


def test_problem_from_yaml_v1_multiple_files():
    """Test loading PEtab version 1 yaml with multiple condition / measurement
    / observable files
    """
    yaml_config = """
    format_version: 1
    parameter_file:
    problems:
    - condition_files: [conditions1.tsv, conditions2.tsv]
      measurement_files: [measurements1.tsv, measurements2.tsv]
      observable_files: [observables1.tsv, observables2.tsv]
      sbml_files: []
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = Path(tmpdir, "problem.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_config)

        for i in (1, 2):
            problem = Problem()
            problem.add_condition(f"condition{i}")
            petab.write_condition_df(
                problem.condition_df, Path(tmpdir, f"conditions{i}.tsv")
            )

            problem.add_measurement(f"observable{i}", f"condition{i}", 1, 1)
            petab.write_measurement_df(
                problem.measurement_df, Path(tmpdir, f"measurements{i}.tsv")
            )

            problem.add_observable(f"observable{i}", 1, 1)
            petab.write_observable_df(
                problem.observable_df, Path(tmpdir, f"observables{i}.tsv")
            )

        petab_problem1 = petab.Problem.from_yaml(yaml_path)

        # test that we can load the problem from a dict with a custom base path
        yaml_config = petab.load_yaml(yaml_path)
        petab_problem2 = petab.Problem.from_yaml(yaml_config, base_path=tmpdir)

    for petab_problem in (petab_problem1, petab_problem2):
        assert petab_problem.measurement_df.shape[0] == 2
        assert petab_problem.observable_df.shape[0] == 2
        assert petab_problem.condition_df.shape[0] == 2


def test_get_required_parameters_for_parameter_table(petab_problem):
    """Test identification of required parameter table parameters.

    NB: currently, this test only checks that observable parameter placeholders
    in noise formulae are correctly identified as not required in the parameter
    table.
    """
    noise_placeholders = petab.observables.get_output_parameters(
        petab_problem.observable_df,
        petab_problem.model,
        observables=False,
        noise=True,
    )
    # The observable parameter (scaling) appears in the noise formula,
    # as part of the proportional error model.
    assert "observableParameter1_obs1" in noise_placeholders

    required_parameters_for_parameter_table = (
        petab.parameters.get_required_parameters_for_parameter_table(
            model=petab_problem.model,
            condition_df=petab_problem.condition_df,
            observable_df=petab_problem.observable_df,
            measurement_df=petab_problem.measurement_df,
        )
    )
    # The observable parameter is correctly recognized as a placeholder,
    # i.e. does not need to be in the parameter table.
    assert (
        "observableParameter1_obs1"
        not in required_parameters_for_parameter_table
    )


@pytest.mark.parametrize("id_", ["NA", "NULL", "null", "None"])
def test_problem_from_files_na_like_ids(tmp_path, caplog, id_):
    """Only empty cells and NaN are read as missing values."""
    model = SbmlModel.from_antimony("species S = 1; k = 1; S' = -k * S")
    model.to_file(tmp_path / "model.xml")
    (tmp_path / "conditions.tsv").write_text(
        f"{CONDITION_ID}\tk\tS\nc1\t{id_}\tNaN\nc2\t2\t\n"
    )
    (tmp_path / "parameters.tsv").write_text(
        f"{PARAMETER_ID}\t{PARAMETER_SCALE}\t{LOWER_BOUND}\t{UPPER_BOUND}\t"
        f"{NOMINAL_VALUE}\t{ESTIMATE}\n"
        f"{id_}\t{LIN}\t0\t10\t1\t1\n"
    )
    (tmp_path / "observables.tsv").write_text(
        f"{OBSERVABLE_ID}\t{OBSERVABLE_FORMULA}\t{NOISE_FORMULA}\n"
        "obs1\tS\tnoiseParameter1_obs1\n"
    )
    (tmp_path / "measurements.tsv").write_text(
        f"{OBSERVABLE_ID}\t{SIMULATION_CONDITION_ID}\t{TIME}\t{MEASUREMENT}\t"
        f"{NOISE_PARAMETERS}\n"
        f"obs1\tc1\t1\t0.5\t{id_}\n"
        "obs1\tc2\t1\t0.3\t1\n"
    )
    (tmp_path / "problem.yaml").write_text(
        "format_version: 1\n"
        "parameter_file: parameters.tsv\n"
        "problems:\n"
        "- sbml_files: [model.xml]\n"
        "  condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n"
        "  observable_files: [observables.tsv]\n"
    )
    problem = Problem.from_yaml(tmp_path / "problem.yaml")

    assert problem.parameter_df.index.tolist() == [id_]
    assert problem.condition_df["k"].tolist() == [id_, "2"]
    assert problem.condition_df["S"].isna().all()
    assert problem.measurement_df[NOISE_PARAMETERS].tolist() == [id_, "1"]
    assert not petab.lint_problem(problem)

    # an undefined `NA` is reported, not ignored
    problem.parameter_df = problem.parameter_df.rename(index={id_: "p"})
    caplog.clear()
    assert petab.lint_problem(problem)
    assert f"parameters table: {{'{id_}'}}" in caplog.text

    # other tables
    (tmp_path / "observables.tsv").write_text(
        f"{OBSERVABLE_ID}\t{OBSERVABLE_FORMULA}\t{NOISE_FORMULA}\n"
        f"{id_}\tS\t{id_}\n"
    )
    df = petab.get_observable_df(tmp_path / "observables.tsv")
    assert df.index.tolist() == [id_]
    assert df[NOISE_FORMULA].tolist() == [id_]

    (tmp_path / "simulations.tsv").write_text(
        f"{OBSERVABLE_ID}\t{SIMULATION_CONDITION_ID}\t{TIME}\t{SIMULATION}\t"
        f"{OBSERVABLE_PARAMETERS}\n"
        f"obs1\tc1\t1\t0.5\t{id_}\n"
    )
    df = petab.get_simulation_df(tmp_path / "simulations.tsv")
    assert df[OBSERVABLE_PARAMETERS].tolist() == [id_]

    (tmp_path / "visualization.tsv").write_text(
        f"{PLOT_ID}\t{LEGEND_ENTRY}\nplot1\t{id_}\n"
    )
    df = petab.get_visualization_df(tmp_path / "visualization.tsv")
    assert df[LEGEND_ENTRY].tolist() == [id_]


def test_get_measurement_df_nan(tmp_path):
    """NaN and nan are missing values."""
    file = tmp_path / "measurements.tsv"
    file.write_text(
        f"{OBSERVABLE_ID}\t{SIMULATION_CONDITION_ID}\t{TIME}\t{MEASUREMENT}\n"
        "obs1\tc1\t1\tNaN\nobs1\tc1\t2\tnan\nobs1\tc1\t3\t\n"
    )
    df = petab.get_measurement_df(file)
    assert df[MEASUREMENT].dtype == float
    assert df[MEASUREMENT].isna().all()
