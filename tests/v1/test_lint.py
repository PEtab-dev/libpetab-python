import os
import re
import shutil
import subprocess
from math import nan
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import petab.v1 as petab
from petab.v1 import lint
from petab.v1.C import *

# import fixtures
pytest_plugins = [
    "tests.v1.test_petab",
]


def test_assert_measured_observables_present():
    # create test model
    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["non-existing1"],
        }
    )

    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1"],
        }
    )
    observable_df = observable_df.set_index(OBSERVABLE_ID)

    with pytest.raises(AssertionError):
        lint.assert_measured_observables_defined(measurement_df, observable_df)


def test_condition_table_is_parameter_free():
    with patch(
        "petab.v1.get_parametric_overrides"
    ) as mock_get_parametric_overrides:
        mock_get_parametric_overrides.return_value = []
        assert lint.condition_table_is_parameter_free(pd.DataFrame()) is True
        mock_get_parametric_overrides.assert_called_once()

        mock_get_parametric_overrides.reset_mock()
        mock_get_parametric_overrides.return_value = ["p1"]
        assert lint.condition_table_is_parameter_free(pd.DataFrame()) is False
        mock_get_parametric_overrides.assert_called_once()


def test_measurement_table_has_timepoint_specific_mappings():
    # Ensure we fail if we have time-point specific assignments

    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs1"],
            SIMULATION_CONDITION_ID: ["condition1", "condition1"],
            PREEQUILIBRATION_CONDITION_ID: [nan, nan],
            TIME: [1.0, 2.0],
            OBSERVABLE_PARAMETERS: ["obsParOverride", ""],
            NOISE_PARAMETERS: ["1.0", 1.0],
        }
    )

    assert (
        lint.measurement_table_has_timepoint_specific_mappings(measurement_df)
        is True
    )

    # both measurements different anyways
    measurement_df.loc[1, OBSERVABLE_ID] = "obs2"
    assert (
        lint.measurement_table_has_timepoint_specific_mappings(measurement_df)
        is False
    )

    # mixed numeric string
    measurement_df.loc[1, OBSERVABLE_ID] = "obs1"
    measurement_df.loc[1, OBSERVABLE_PARAMETERS] = "obsParOverride"
    assert (
        lint.measurement_table_has_timepoint_specific_mappings(measurement_df)
        is False
    )

    # different numeric values
    measurement_df.loc[1, NOISE_PARAMETERS] = 2.0
    assert (
        lint.measurement_table_has_timepoint_specific_mappings(measurement_df)
        is True
    )
    assert (
        lint.measurement_table_has_timepoint_specific_mappings(
            measurement_df, allow_scalar_numeric_noise_parameters=True
        )
        is False
    )


def test_observable_table_has_nontrivial_noise_formula():
    # Ensure we fail if we have nontrivial noise formulas

    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: [
                "0obsPar1noisePar",
                "2obsPar0noisePar",
                "3obsPar0noisePar",
            ],
            OBSERVABLE_FORMULA: ["1.0", "1.0", "1.0"],
            NOISE_FORMULA: [
                "noiseParameter1_0obsPar1noisePar + 3.0",
                1e18,
                "1e18",
            ],
        }
    )

    assert (
        lint.observable_table_has_nontrivial_noise_formula(observable_df)
        is True
    )

    observable_df.loc[0, NOISE_FORMULA] = "sigma1"

    assert (
        lint.observable_table_has_nontrivial_noise_formula(observable_df)
        is False
    )


def test_assert_overrides_match_parameter_count():
    # Ensure we recognize and fail if we have wrong number of overrides
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["0obsPar1noisePar", "2obsPar0noisePar"],
            OBSERVABLE_FORMULA: [
                "1.0",
                (
                    "observableParameter1_2obsPar0noisePar + "
                    "observableParameter2_2obsPar0noisePar"
                ),
            ],
            NOISE_FORMULA: ["noiseParameter1_0obsPar1noisePar", "1.0"],
        }
    )
    observable_df = observable_df.set_index(OBSERVABLE_ID)

    measurement_df_orig = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["0obsPar1noisePar", "2obsPar0noisePar"],
            SIMULATION_CONDITION_ID: ["condition1", "condition1"],
            PREEQUILIBRATION_CONDITION_ID: ["", ""],
            TIME: [1.0, 2.0],
            OBSERVABLE_PARAMETERS: ["", "override1;override2"],
            NOISE_PARAMETERS: ["noiseParOverride", ""],
        }
    )

    # valid
    petab.assert_overrides_match_parameter_count(
        measurement_df_orig, observable_df
    )

    # 0 noise parameters given, 1 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[0, NOISE_PARAMETERS] = ""
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 2 noise parameters given, 1 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[0, NOISE_PARAMETERS] = "noiseParOverride;oneTooMuch"
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 1 noise parameter given, 0 allowed
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[1, NOISE_PARAMETERS] = "oneTooMuch"
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 0 observable parameters given, 2 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[1, OBSERVABLE_PARAMETERS] = ""
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 1 observable parameters given, 2 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[1, OBSERVABLE_PARAMETERS] = "oneMissing"
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 3 observable parameters given, 2 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[1, OBSERVABLE_PARAMETERS] = (
        "override1;override2;oneTooMuch"
    )
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )

    # 1 observable parameters given, 0 expected
    measurement_df = measurement_df_orig.copy()
    measurement_df.loc[0, OBSERVABLE_PARAMETERS] = "oneTooMuch"
    with pytest.raises(AssertionError):
        petab.assert_overrides_match_parameter_count(
            measurement_df, observable_df
        )


def test_assert_no_leading_trailing_whitespace():
    test_df = pd.DataFrame(
        data={
            "testId": ["name1 ", "name2"],
            "testText ": [" name1", "name2"],
            "testNumeric": [1.0, 2.0],
            "testNone": None,
        }
    )

    with pytest.raises(AssertionError):
        lint.assert_no_leading_trailing_whitespace(
            test_df.columns.values, "test"
        )

    with pytest.raises(AssertionError):
        lint.assert_no_leading_trailing_whitespace(
            test_df["testId"].values, "testId"
        )

    with pytest.raises(AssertionError):
        lint.assert_no_leading_trailing_whitespace(
            test_df["testText "].values, "testText"
        )

    lint.assert_no_leading_trailing_whitespace(
        test_df["testNumeric"].values, "testNumeric"
    )

    lint.assert_no_leading_trailing_whitespace(
        test_df["testNone"].values, "testNone"
    )


def test_assert_model_parameters_in_condition_or_parameter_table():
    from petab.v1.models.sbml_model import SbmlModel

    ant_model = """
    parameter1 = 0.0
    noiseParameter1_ = 0.0
    observableParameter1_ = 0.0
    """
    sbml_model = SbmlModel.from_antimony(ant_model)
    assert sbml_model.is_valid()

    lint.assert_model_parameters_in_condition_or_parameter_table(
        sbml_model, pd.DataFrame(columns=["parameter1"]), pd.DataFrame()
    )

    lint.assert_model_parameters_in_condition_or_parameter_table(
        sbml_model, pd.DataFrame(), pd.DataFrame(index=["parameter1"])
    )

    with pytest.raises(AssertionError):
        lint.assert_model_parameters_in_condition_or_parameter_table(
            sbml_model,
            pd.DataFrame(columns=["parameter1"]),
            pd.DataFrame(index=["parameter1"]),
        )

    lint.assert_model_parameters_in_condition_or_parameter_table(
        sbml_model, pd.DataFrame(), pd.DataFrame()
    )

    sbml_model = SbmlModel.from_antimony(
        ant_model + "\nparameter2 = 0\nparameter1 := parameter2"
    )
    assert sbml_model.is_valid()
    lint.assert_model_parameters_in_condition_or_parameter_table(
        sbml_model, pd.DataFrame(), pd.DataFrame()
    )


@pytest.mark.parametrize(
    "override_column", [OBSERVABLE_PARAMETERS, NOISE_PARAMETERS]
)
def test_override_must_not_be_condition_column(override_column):
    """Override values must not be condition table columns."""
    from petab.v1.models.sbml_model import SbmlModel

    model = SbmlModel.from_antimony("species A = 1; k = 1; J0: A -> ; k * A")
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs_a"],
            OBSERVABLE_FORMULA: ["observableParameter1_obs_a * A"],
            NOISE_FORMULA: ["noiseParameter1_obs_a"],
        }
    ).set_index(OBSERVABLE_ID)
    condition_df = pd.DataFrame(
        data={CONDITION_ID: ["c1"], CONDITION_NAME: ["c 1"], "k": [2.0]}
    ).set_index(CONDITION_ID)
    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs_a"],
            SIMULATION_CONDITION_ID: ["c1"],
            TIME: [1.0],
            MEASUREMENT: [5.0],
            OBSERVABLE_PARAMETERS: ["1.0"],
            NOISE_PARAMETERS: ["1.0"],
        }
    )
    # `conditionName` is not a condition table column in this sense
    measurement_df[override_column] = CONDITION_NAME
    parameter_df = pd.DataFrame(
        data={PARAMETER_ID: [CONDITION_NAME], ESTIMATE: [1]}
    ).set_index(PARAMETER_ID)
    args = (parameter_df, model, observable_df, measurement_df, condition_df)

    lint.assert_all_parameters_present_in_parameter_df(*args)

    measurement_df[override_column] = "k"
    with pytest.raises(AssertionError, match=r"condition table columns.*k"):
        lint.assert_all_parameters_present_in_parameter_df(*args)


def test_assert_noise_distributions_valid():
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["0obsPar1noisePar", "2obsPar0noisePar"],
            NOISE_PARAMETERS: ["", ""],
            NOISE_DISTRIBUTION: ["", ""],
        }
    )
    observable_df = observable_df.set_index([OBSERVABLE_ID])

    lint.assert_noise_distributions_valid(observable_df)

    observable_df[OBSERVABLE_TRANSFORMATION] = [LIN, LOG]
    observable_df[NOISE_DISTRIBUTION] = [NORMAL, ""]
    lint.assert_noise_distributions_valid(observable_df)

    observable_df[NOISE_DISTRIBUTION] = ["Normal", ""]
    with pytest.raises(ValueError):
        lint.assert_noise_distributions_valid(observable_df)

    observable_df = observable_df.drop(columns=NOISE_DISTRIBUTION)
    lint.assert_noise_distributions_valid(observable_df)


def test_check_measurement_df():
    """Check measurement (and observable) tables"""
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["0obsPar1noisePar", "2obsPar0noisePar"],
            OBSERVABLE_FORMULA: ["", ""],
            NOISE_FORMULA: ["", ""],
            NOISE_DISTRIBUTION: ["", ""],
        }
    )
    observable_df = observable_df.set_index([OBSERVABLE_ID])

    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["0obsPar1noisePar", "2obsPar0noisePar"],
            SIMULATION_CONDITION_ID: ["condition1", "condition1"],
            PREEQUILIBRATION_CONDITION_ID: ["", ""],
            TIME: [1.0, 2.0],
            MEASUREMENT: [1.0, 2.0],
            OBSERVABLE_PARAMETERS: ["", ""],
            NOISE_PARAMETERS: ["", ""],
        }
    )

    lint.check_measurement_df(measurement_df, observable_df)

    # Incompatible measurement and transformation
    observable_df[OBSERVABLE_TRANSFORMATION] = [LOG, ""]
    measurement_df[MEASUREMENT] = [-1.0, 0.0]
    with pytest.raises(ValueError):
        lint.check_measurement_df(measurement_df, observable_df)


def test_check_parameter_bounds():
    lint.check_parameter_bounds(
        pd.DataFrame({LOWER_BOUND: [1], UPPER_BOUND: [2], ESTIMATE: [1]})
    )

    with pytest.raises(AssertionError):
        lint.check_parameter_bounds(
            pd.DataFrame({LOWER_BOUND: [3], UPPER_BOUND: [2], ESTIMATE: [1]})
        )

    with pytest.raises(AssertionError):
        lint.check_parameter_bounds(
            pd.DataFrame(
                {
                    LOWER_BOUND: [-1],
                    UPPER_BOUND: [2],
                    ESTIMATE: [1],
                    PARAMETER_SCALE: [LOG10],
                }
            )
        )

    with pytest.raises(AssertionError):
        lint.check_parameter_bounds(
            pd.DataFrame(
                {
                    LOWER_BOUND: [-1],
                    UPPER_BOUND: [2],
                    ESTIMATE: [1],
                    PARAMETER_SCALE: [LOG],
                }
            )
        )


def test_check_parameter_bounds_string_values():
    # numeric strings are compared as numbers, not lexicographically
    lint.check_parameter_bounds(
        pd.DataFrame({LOWER_BOUND: ["9"], UPPER_BOUND: [10], ESTIMATE: ["1"]})
    )
    with pytest.raises(AssertionError, match="greater than"):
        lint.check_parameter_bounds(
            pd.DataFrame(
                {LOWER_BOUND: ["20"], UPPER_BOUND: [10], ESTIMATE: ["1"]}
            )
        )
    # not estimated
    lint.check_parameter_bounds(
        pd.DataFrame({LOWER_BOUND: ["20"], UPPER_BOUND: [10], ESTIMATE: ["0"]})
    )


def test_check_parameter_bounds_reports_all():
    df = pd.DataFrame(
        {
            PARAMETER_ID: ["p1", "p2", "p3", "p4", "p5", "p6"],
            LOWER_BOUND: ["", np.nan, 3, 3, 0, -1],
            UPPER_BOUND: [1, 1, 2, 2, 1, 1],
            ESTIMATE: [1, 1, 1, 0, 1, 1],
            PARAMETER_SCALE: [LIN, LIN, LIN, LIN, LOG10, LOG],
        }
    ).set_index(PARAMETER_ID)

    with pytest.raises(AssertionError, match=r"missing for \['p1', 'p2'\]"):
        lint.check_parameter_bounds(df)

    df = df.drop(["p1", "p2"])
    with pytest.raises(AssertionError, match=r"greater .* for \['p3'\]"):
        lint.check_parameter_bounds(df)

    df = df.drop("p3")
    with pytest.raises(AssertionError, match=r"negative for \['p6'\]"):
        lint.check_parameter_bounds(df)

    df = df.drop("p6")
    with pytest.raises(AssertionError, match=r"zero for \['p5'\]"):
        lint.check_parameter_bounds(df)

    df[INITIALIZATION_PRIOR_TYPE] = [NORMAL, NORMAL]
    lint.check_parameter_bounds(df)


def test_assert_parameter_estimate_is_boolean():
    valid = [0, 1, 0.0, 1.0, np.int64(1), np.float32(0), "0", "1"]
    lint.assert_parameter_estimate_is_boolean(
        pd.DataFrame({ESTIMATE: pd.Series(valid, dtype=object)})
    )

    for invalid in (
        *("abc", "", "1.0", "+1", "01", " 1", "true"),
        *(True, False, 1 + 0j, nan, None, pd.NA, 0.5, 2, -1, float("inf")),
    ):
        df = pd.DataFrame(
            {
                ESTIMATE: pd.Series(
                    [1, invalid], index=["p_valid", "p_invalid"], dtype=object
                )
            }
        )
        with pytest.raises(AssertionError) as excinfo:
            lint.assert_parameter_estimate_is_boolean(df)
        assert "p_invalid" in str(excinfo.value)
        assert "p_valid" not in str(excinfo.value)


def test_assert_parameter_bounds_are_numeric():
    # missing values are allowed here
    valid = [0, 1.5, "1e-3", "-inf", nan, None, pd.NA, ""]
    df = pd.DataFrame(
        {
            LOWER_BOUND: pd.Series(valid, dtype=object),
            UPPER_BOUND: pd.Series(valid, dtype=object),
        }
    )
    lint.assert_parameter_bounds_are_numeric(df)

    for column in (LOWER_BOUND, UPPER_BOUND):
        df = pd.DataFrame(
            {
                LOWER_BOUND: [1, 1],
                UPPER_BOUND: [2, 2],
            },
            index=["p_valid", "p_invalid"],
            dtype=object,
        )
        for invalid in ("abc", "nan", "1_0", 1 + 0j, True):
            df.loc["p_invalid", column] = invalid
            with pytest.raises(AssertionError, match=column) as excinfo:
                lint.assert_parameter_bounds_are_numeric(df)
            assert "p_invalid" in str(excinfo.value)
            assert "p_valid" not in str(excinfo.value)


def test_assert_parameter_prior_type_is_valid():
    """Check lint.assert_parameter_prior_type_is_valid."""
    lint.assert_parameter_prior_type_is_valid(
        pd.DataFrame(
            {
                INITIALIZATION_PRIOR_TYPE: [UNIFORM, LAPLACE, ""],
                OBJECTIVE_PRIOR_TYPE: [NORMAL, LOG_NORMAL, ""],
            }
        )
    )
    lint.assert_parameter_prior_type_is_valid(pd.DataFrame())

    with pytest.raises(AssertionError):
        lint.assert_parameter_prior_type_is_valid(
            pd.DataFrame({INITIALIZATION_PRIOR_TYPE: ["normel"]})
        )


def test_assert_parameter_prior_parameters_are_valid():
    """Check lint.assert_parameter_prior_parameters_are_valid."""
    parameter_df = pd.DataFrame(
        {
            INITIALIZATION_PRIOR_TYPE: [UNIFORM, "", ""],
            INITIALIZATION_PRIOR_PARAMETERS: ["0;1", "10;20", ""],
            OBJECTIVE_PRIOR_PARAMETERS: ["0;20", "10;20", ""],
        }
    )

    lint.assert_parameter_prior_parameters_are_valid(parameter_df)

    with pytest.raises(AssertionError):
        lint.assert_parameter_prior_parameters_are_valid(
            pd.DataFrame({INITIALIZATION_PRIOR_TYPE: [NORMAL]})
        )

    with pytest.raises(AssertionError):
        lint.assert_parameter_prior_parameters_are_valid(
            pd.DataFrame({OBJECTIVE_PRIOR_PARAMETERS: ["0;1;2"]})
        )


def test_petablint_succeeds():
    """Run petablint and ensure we exit successfully for a file that should
    contain no errors
    """
    script_path = os.path.abspath(os.path.dirname(__file__))
    yaml_file = os.path.join(
        script_path, "../../doc/example/example_Fujita/Fujita.yaml"
    )
    subprocess.run(["petablint", "-v", yaml_file], check=True)  # noqa: S603,S607


def _write_composite_problem(tmp_path) -> Path:
    """Write a PEtab v1 problem with two models, based on the Fujita
    example."""
    fujita_dir = os.path.join(
        os.path.dirname(__file__), "../../doc/example/example_Fujita"
    )
    sub_problem = {
        SBML_FILES: ["Fujita_model.xml"],
        CONDITION_FILES: ["Fujita_experimentalCondition.tsv"],
        MEASUREMENT_FILES: ["Fujita_measurementData.tsv"],
        OBSERVABLE_FILES: ["Fujita_observables.tsv"],
    }
    yaml_config = {
        FORMAT_VERSION: 1,
        PARAMETER_FILE: "Fujita_parameters.tsv",
        PROBLEMS: [sub_problem, sub_problem],
    }
    for file_name in [
        yaml_config[PARAMETER_FILE],
        *(f for files in sub_problem.values() for f in files),
    ]:
        shutil.copy(os.path.join(fujita_dir, file_name), tmp_path)
    yaml_file = tmp_path / "problem.yaml"
    petab.yaml.write_yaml(yaml_config, yaml_file)
    assert petab.is_composite_problem(yaml_file)
    return yaml_file


def test_petablint_composite_problem_fails(tmp_path):
    """Check that petablint fails for composite problems, which it cannot
    validate, instead of reporting success."""
    yaml_file = _write_composite_problem(tmp_path)

    result = subprocess.run(  # noqa: S603
        ["petablint", str(yaml_file)],  # noqa: S607
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "multiple models" in result.stderr
    assert "Traceback" not in result.stderr


def test_lint_problem_composite_problem_raises():
    """Check that lint_problem raises a clear error for composite
    problems."""
    fujita_yaml = os.path.join(
        os.path.dirname(__file__),
        "../../doc/example/example_Fujita/Fujita.yaml",
    )
    problem = petab.Problem.from_yaml(fujita_yaml)
    composite_problem = petab.CompositeProblem(
        parameter_df=problem.parameter_df, problems=[problem, problem]
    )

    with pytest.raises(NotImplementedError, match="multiple models"):
        lint.lint_problem(composite_problem)


def test_assert_measurement_conditions_present_in_condition_table():
    condition_df = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1", "condition2"],
            CONDITION_NAME: ["", "Condition 2"],
            "fixedParameter1": [1.0, 2.0],
        }
    )
    condition_df = condition_df.set_index(CONDITION_ID)

    measurement_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["", ""],
            SIMULATION_CONDITION_ID: ["condition1", "condition1"],
            TIME: [1.0, 2.0],
            MEASUREMENT: [1.0, 2.0],
            OBSERVABLE_PARAMETERS: ["", ""],
            NOISE_PARAMETERS: ["", ""],
        }
    )

    # check we can handle missing preeq condition
    lint.assert_measurement_conditions_present_in_condition_table(
        measurement_df=measurement_df, condition_df=condition_df
    )

    # check we can handle preeq condition
    measurement_df[PREEQUILIBRATION_CONDITION_ID] = [
        "condition1",
        "condition2",
    ]

    lint.assert_measurement_conditions_present_in_condition_table(
        measurement_df=measurement_df, condition_df=condition_df
    )

    # check we detect missing condition
    measurement_df[PREEQUILIBRATION_CONDITION_ID] = [
        "missing_condition1",
        "missing_condition2",
    ]
    with pytest.raises(AssertionError):
        lint.assert_measurement_conditions_present_in_condition_table(
            measurement_df=measurement_df, condition_df=condition_df
        )


def test_check_condition_df():
    """Check that we correctly detect errors in condition table"""

    from petab.v1.models.sbml_model import SbmlModel

    model = SbmlModel.from_antimony("")

    condition_df = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1"],
            "p1": [nan],
        }
    )
    condition_df = condition_df.set_index(CONDITION_ID)

    # parameter missing in model
    with pytest.raises(AssertionError):
        lint.check_condition_df(condition_df, model)

    # fix by adding output parameter
    observable_df = pd.DataFrame(
        {
            OBSERVABLE_ID: ["obs1"],
            OBSERVABLE_FORMULA: ["p1"],
        }
    )
    lint.check_condition_df(condition_df, model, observable_df)

    # fix by adding parameter
    model = SbmlModel.from_antimony("p1 = 1")
    lint.check_condition_df(condition_df, model)

    # species missing in model
    condition_df["s1"] = [3.0]
    with pytest.raises(AssertionError):
        lint.check_condition_df(condition_df, model)

    # fix:
    model = SbmlModel.from_antimony("p1 = 1; species s1 = 1")
    lint.check_condition_df(condition_df, model)

    # compartment missing in model
    condition_df["c2"] = [4.0]
    with pytest.raises(AssertionError):
        lint.check_condition_df(condition_df, model)

    # fix:
    model = SbmlModel.from_antimony(
        "p1 = 1; species s1 = 1; compartment c2 = 1"
    )
    lint.check_condition_df(condition_df, model)


def test_check_ids():
    """Test check_ids"""
    lint.check_ids(["a1", "_1"])

    with pytest.raises(ValueError):
        lint.check_ids(["1"])


def test_check_parameter_df():
    """Check lint.check_parameter_df."""
    parameter_df = pd.DataFrame(
        {
            PARAMETER_ID: ["par0", "par1", "par2"],
            PARAMETER_SCALE: [LOG10, LOG10, LIN],
            NOMINAL_VALUE: [1e-2, 1e-3, 1e-4],
            ESTIMATE: [1, 1, 0],
            LOWER_BOUND: [1e-5, 1e-6, 1e-7],
            UPPER_BOUND: [1e5, 1e6, 1e7],
        }
    ).set_index(PARAMETER_ID)
    parameter_df[NOMINAL_VALUE] = parameter_df[NOMINAL_VALUE].astype("object")
    lint.check_parameter_df(df=parameter_df)

    # NOMINAL_VALUE missing for estimated parameter is fine
    parameter_df.loc["par1", NOMINAL_VALUE] = nan
    lint.check_parameter_df(df=parameter_df)

    # NOMINAL_VALUE missing for non-estimated parameter
    for missing_value in (nan, None, pd.NA):
        parameter_df.loc["par2", NOMINAL_VALUE] = missing_value
        with pytest.raises(AssertionError, match=r"missing for \['par2'\]"):
            lint.check_parameter_df(df=parameter_df)
    # ... with float column, as from `get_parameter_df`
    parameter_df.loc["par2", NOMINAL_VALUE] = nan
    float_df = parameter_df.astype({NOMINAL_VALUE: float})
    with pytest.raises(AssertionError, match=r"missing for \['par2'\]"):
        lint.check_parameter_df(df=float_df)
    # ... with string ESTIMATE column
    str_df = parameter_df.astype({ESTIMATE: str})
    with pytest.raises(AssertionError, match=r"missing for \['par2'\]"):
        lint.check_parameter_df(df=str_df)
    str_df.loc["par2", NOMINAL_VALUE] = 1.0
    lint.check_parameter_df(df=str_df)

    # NOMINAL_VALUE empty, for non-estimated parameter
    parameter_df.loc["par2", NOMINAL_VALUE] = ""
    with pytest.raises(AssertionError, match=r"missing for \['par2'\]"):
        lint.check_parameter_df(df=parameter_df)

    # NOMINAL_VALUE non-numeric, for non-estimated parameter
    parameter_df.loc["par2", NOMINAL_VALUE] = "abc"
    with pytest.raises(AssertionError, match="Expected numeric values"):
        lint.check_parameter_df(df=parameter_df)

    # NOMINAL_VALUE non-numeric, for estimated parameter
    parameter_df.loc["par2", NOMINAL_VALUE] = 1.0
    parameter_df.loc["par1", NOMINAL_VALUE] = "abc"
    with pytest.raises(AssertionError, match=r"\{'par1': 'abc'\}"):
        lint.check_parameter_df(df=parameter_df)

    # NOMINAL_VALUE column missing, but non-estimated parameter
    del parameter_df[NOMINAL_VALUE]
    with pytest.raises(AssertionError):
        lint.check_parameter_df(df=parameter_df)


def test_check_observable_df():
    """Check that we correctly detect errors in observable table"""
    observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["obs1", "obs2"],
            OBSERVABLE_FORMULA: ["x1", "x2"],
            NOISE_FORMULA: ["sigma1", "sigma2"],
        }
    ).set_index(OBSERVABLE_ID)

    lint.check_observable_df(observable_df)

    # Check that duplicated observables ids are detected
    bad_observable_df = observable_df.copy()
    bad_observable_df.index = ["obs1", "obs1"]
    with pytest.raises(AssertionError):
        lint.check_observable_df(bad_observable_df)

    # Check that missing noiseFormula is detected
    bad_observable_df = observable_df.copy()
    bad_observable_df.loc["obs1", NOISE_FORMULA] = nan
    with pytest.raises(AssertionError):
        lint.check_observable_df(bad_observable_df)


def _placeholder_problem(
    model: str = "species x = 1; k = 1; p = 1",
) -> petab.Problem:
    """A valid problem with placeholders of observable `obs1`."""
    from petab.v1.models.sbml_model import SbmlModel

    return petab.Problem(
        model=SbmlModel.from_antimony(model),
        condition_df=pd.DataFrame(
            {CONDITION_ID: ["c1"], "k": [1.0]}
        ).set_index(CONDITION_ID),
        observable_df=pd.DataFrame(
            {
                OBSERVABLE_ID: ["obs1"],
                OBSERVABLE_FORMULA: ["observableParameter1_obs1 * x"],
                NOISE_FORMULA: ["noiseParameter1_obs1"],
            }
        ).set_index(OBSERVABLE_ID),
        measurement_df=pd.DataFrame(
            {
                OBSERVABLE_ID: ["obs1"],
                SIMULATION_CONDITION_ID: ["c1"],
                TIME: [1.0],
                MEASUREMENT: [1.0],
                OBSERVABLE_PARAMETERS: ["2"],
                NOISE_PARAMETERS: ["1"],
            }
        ),
        parameter_df=pd.DataFrame(
            {
                PARAMETER_ID: ["p"],
                PARAMETER_SCALE: [LIN],
                LOWER_BOUND: [0.0],
                UPPER_BOUND: [10.0],
                NOMINAL_VALUE: [1.0],
                ESTIMATE: [1],
            }
        ).set_index(PARAMETER_ID),
    )


def _set_column(table: str, column: str, value):
    """Get a function that sets a column of a table of a problem."""

    def modify(problem):
        getattr(problem, table)[column] = value

    return modify


def _add_observable(problem, observable_id, formula):
    problem.observable_df.loc[observable_id] = [formula, "1"]


@pytest.mark.parametrize(
    "modify, expected",
    [
        (
            lambda p: setattr(
                p,
                "model",
                _placeholder_problem(
                    "species x = 1; k = 1; p = 1; noiseParameter1_obs1 = 1"
                ).model,
            ),
            "`noiseParameter1_obs1` of observable `obs1` (model entity)",
        ),
        (
            _set_column("condition_df", "observableParameter1_obs1", 1.0),
            (
                "`observableParameter1_obs1` of observable `obs1` "
                "(condition table column)"
            ),
        ),
        (
            lambda p: _add_observable(p, "observableParameter1_obs1", "x"),
            "`observableParameter1_obs1` of observable `obs1` (observable ID)",
        ),
        (
            lambda p: _add_observable(p, "obs2", "noiseParameter1_obs1 * x"),
            (
                "`noiseParameter1_obs1` of observable `obs1` "
                "(used in observable `obs2`)"
            ),
        ),
        (
            _set_column("condition_df", "k", "observableParameter1_obs1 + 1"),
            (
                "`observableParameter1_obs1` of observable `obs1` "
                "(used in the condition table)"
            ),
        ),
        (
            _set_column(
                "measurement_df", NOISE_PARAMETERS, "observableParameter1_obs1"
            ),
            (
                "`observableParameter1_obs1` of observable `obs1` "
                "(used in the measurement table)"
            ),
        ),
        (
            _set_column(
                "observable_df",
                OBSERVABLE_FORMULA,
                "observableParameter1_obs1 * x * noiseParameter1_obs1",
            ),
            (
                "`noiseParameter1_obs1` of observable `obs1` "
                "(used in the observable formula)"
            ),
        ),
    ],
)
def test_assert_placeholders_only_used_in_own_observable(modify, expected):
    problem = _placeholder_problem()
    lint.assert_placeholders_only_used_in_own_observable(problem)

    modify(problem)
    with pytest.raises(AssertionError) as excinfo:
        lint.assert_placeholders_only_used_in_own_observable(problem)
    assert str(excinfo.value).endswith(expected)


def test_assert_placeholders_only_used_in_own_observable_missing_column():
    problem = _placeholder_problem()
    problem.observable_df = problem.observable_df.drop(columns=NOISE_FORMULA)
    lint.assert_placeholders_only_used_in_own_observable(problem)


def test_lint_problem_placeholders_only_used_in_own_observable():
    assert lint.lint_problem(_placeholder_problem()) is False
    problem = _placeholder_problem(
        "species x = 1; k = 1; p = 1; observableParameter1_obs1 = 1"
    )
    with patch.object(lint.logger, "error") as error:
        assert lint.lint_problem(problem) is True
    assert any(
        "`observableParameter1_obs1` of observable `obs1` (model entity)"
        in str(call.args[0])
        for call in error.call_args_list
    )


@pytest.mark.parametrize(
    "column,value,expected",
    [
        (ESTIMATE, "abc", "Expected 0 or 1"),
        (ESTIMATE, nan, "Expected 0 or 1"),
        (LOWER_BOUND, "abc", "Expected numeric values in `lowerBound`"),
        (UPPER_BOUND, "ten", "Expected numeric values in `upperBound`"),
    ],
)
def test_lint_problem_invalid_parameter_values(column, value, expected):
    """Invalid parameter table values are reported, not raised."""
    problem = _placeholder_problem()
    problem.parameter_df[column] = pd.Series(
        [value], index=problem.parameter_df.index, dtype=object
    )
    with patch.object(lint.logger, "error") as error:
        assert lint.lint_problem(problem) is True
    assert any(
        expected in str(call.args[0]) and "'p'" in str(call.args[0])
        for call in error.call_args_list
    )


def test_condition_ids_are_unique():
    condition_df = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1", "condition1"],
            "parameter1": [1.0, 2.0],
        }
    )
    condition_df = condition_df.set_index(CONDITION_ID)

    with pytest.raises(AssertionError):
        lint.check_condition_df(condition_df)

    condition_df.index = ["condition0", "condition1"]
    condition_df.index.name = "conditionId"
    lint.check_condition_df(condition_df)


def test_parameter_ids_are_unique():
    parameter_df = pd.DataFrame(
        {
            PARAMETER_ID: ["par0", "par0"],
            PARAMETER_SCALE: [LIN, LIN],
            ESTIMATE: [1, 1],
            LOWER_BOUND: [1e-5, 1e-6],
            UPPER_BOUND: [1e5, 1e6],
        }
    ).set_index(PARAMETER_ID)

    with pytest.raises(AssertionError):
        lint.check_parameter_df(parameter_df)

    parameter_df.index = ["par0", "par1"]
    parameter_df.index.name = "parameterId"
    lint.check_parameter_df(parameter_df)


def test_check_positive_bounds_for_scaled_parameters():
    parameter_df = pd.DataFrame(
        {
            PARAMETER_ID: ["par"],
            PARAMETER_SCALE: [LOG10],
            ESTIMATE: [1],
            LOWER_BOUND: [0.0],
            UPPER_BOUND: [1],
        }
    ).set_index(PARAMETER_ID)

    with pytest.raises(AssertionError, match="positive"):
        lint.check_parameter_df(parameter_df)


_FUJITA_DIR = Path(__file__).parents[2] / "doc" / "example" / "example_Fujita"


@pytest.mark.parametrize(
    "table, file_name",
    [
        ("condition", "Fujita_experimentalCondition.tsv"),
        ("measurement", "Fujita_measurementData.tsv"),
        ("observable", "Fujita_observables.tsv"),
        ("parameter", "Fujita_parameters.tsv"),
        ("visualization", "Fujita_visuSpec_small.tsv"),
        ("simulation", "Fujita_simulatedData.tsv"),
    ],
)
def test_read_duplicate_columns(table, file_name, tmp_path):
    """Duplicate columns in table files are reported."""
    df = pd.read_csv(_FUJITA_DIR / file_name, sep="\t")
    reader = getattr(petab, f"get_{table}_df")
    file = tmp_path / "table.tsv"
    df.to_csv(file, sep="\t", index=False)
    reader(file)

    for column in df.columns:
        # `pandas.read_csv` would rename the duplicate to `<column>.1`
        dup_df = pd.concat([df, df[[column]]], axis=1)
        dup_df.to_csv(file, sep="\t", index=False)
        with pytest.raises(
            petab.DuplicateColumnsError,
            match=f"^{table.capitalize()} table has duplicate column.*: "
            f"{re.escape(column)}\\. File: .*table\\.tsv$",
        ) as exc_info:
            reader(file)
        assert exc_info.value.table == table
        assert exc_info.value.duplicate_columns == [column]

    # columns that only look like renamed duplicates are fine
    df.assign(**{f"{df.columns[0]}.1": "x"}).to_csv(
        file, sep="\t", index=False
    )
    reader(file)


@pytest.mark.parametrize(
    "table",
    ["condition", "observable", "measurement", "parameter", "visualization"],
)
def test_lint_problem_duplicate_columns(table, caplog):
    """Duplicate columns are reported by lint_problem, not raised."""
    problem = petab.Problem.from_yaml(_FUJITA_DIR / "Fujita.yaml")
    problem.visualization_df = petab.get_visualization_df(
        _FUJITA_DIR / "visuSpecs" / "Fujita_visuSpec_2.tsv"
    )
    df = getattr(problem, f"{table}_df")
    assert not lint.lint_problem(problem)

    for column in df.columns:
        dup_df = pd.concat([df, df[[column]]], axis=1)
        caplog.clear()
        setattr(problem, f"{table}_df", dup_df)
        assert lint.lint_problem(problem)
        assert (
            f"{table.capitalize()} table has duplicate column(s): {column}."
            in caplog.text
        )
        if table == "visualization":
            # there is no `check_visualization_df`
            continue
        with pytest.raises(
            AssertionError, match=f"duplicate column.*: {re.escape(column)}"
        ):
            getattr(lint, f"check_{table}_df")(dup_df)
