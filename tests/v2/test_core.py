import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from pandas.testing import assert_frame_equal
from pydantic import AnyUrl, ValidationError
from sympy.abc import x, y

import petab.v2 as petab
from petab.v1.distributions import Normal
from petab.v2 import C
from petab.v2.C import (
    CONDITION_ID,
    ESTIMATE,
    LOWER_BOUND,
    MODEL_ENTITY_ID,
    NAME,
    NOISE_FORMULA,
    NOMINAL_VALUE,
    OBSERVABLE_FORMULA,
    OBSERVABLE_ID,
    PARAMETER_ID,
    PETAB_ENTITY_ID,
    TARGET_ID,
    TARGET_VALUE,
    UPPER_BOUND,
)
from petab.v2.core import *
from petab.v2.core import ExtensionConfig, ModelFile
from petab.v2.lint import CheckUnusedConditions, ValidationIssueSeverity
from petab.v2.models.sbml_model import SbmlModel
from petab.v2.petab1to2 import petab1to2

example_dir_fujita = Path(__file__).parents[2] / "doc/example/example_Fujita"


def test_observable_table_round_trip():
    file = example_dir_fujita / "Fujita_observables.tsv"
    observables = ObservableTable.from_tsv(file)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_file = Path(tmp_dir) / "observables.tsv"
        observables.rel_path = tmp_file
        observables.to_tsv()
        observables2 = ObservableTable.from_tsv(tmp_file)
        assert observables == observables2


@pytest.mark.filterwarnings(
    "ignore:.*Parameter scales are not supported in PEtab v2.*:UserWarning"
)
def test_condition_table_round_trip():
    with tempfile.TemporaryDirectory() as tmp_dir:
        petab1to2(example_dir_fujita / "Fujita.yaml", tmp_dir)
        file = Path(tmp_dir, "Fujita_experimentalCondition.tsv")
        conditions = ConditionTable.from_tsv(file)
        tmp_file = Path(tmp_dir) / "conditions.tsv"
        conditions.rel_path = tmp_file
        conditions.to_tsv()
        conditions2 = ConditionTable.from_tsv(tmp_file)
        assert conditions == conditions2


@pytest.mark.parametrize(
    "table_cls,df",
    [
        (
            ParameterTable,
            pd.DataFrame(
                {
                    PARAMETER_ID: ["k1", "k2"],
                    LOWER_BOUND: [0.1, 0.1],
                    UPPER_BOUND: [10.0, 10.0],
                    NOMINAL_VALUE: [1.0, 2.0],
                    ESTIMATE: [True, False],
                }
            ),
        ),
        (
            ObservableTable,
            pd.DataFrame(
                {
                    OBSERVABLE_ID: ["obs1", "obs2"],
                    OBSERVABLE_FORMULA: ["x", "y"],
                    NOISE_FORMULA: ["1", "2"],
                }
            ),
        ),
        (
            MeasurementTable,
            pd.DataFrame(
                {
                    C.OBSERVABLE_ID: ["obs1", "obs2"],
                    C.EXPERIMENT_ID: ["exp1", "exp1"],
                    C.TIME: [0.0, 1.0],
                    C.MEASUREMENT: [1.0, 2.0],
                }
            ),
        ),
        (
            MappingTable,
            pd.DataFrame(
                {
                    PETAB_ENTITY_ID: ["a", "b"],
                    MODEL_ENTITY_ID: ["1a", "1b"],
                }
            ),
        ),
    ],
)
def test_from_df_ignores_unnamed_index(table_cls, df):
    """Unnamed indices must not end up as extra columns."""
    # non-default unnamed index
    df.index = [5, 7]
    df_orig = df.copy()
    table = table_cls.from_df(df)
    assert_frame_equal(df, df_orig)
    out_df = table.to_df()
    cols = set(out_df.columns) | set(filter(None, out_df.index.names))
    assert not cols & {"index", "level_0"}
    assert table_cls.from_df(out_df) == table

    # a named index is kept as a column
    id_col = df.columns[0]
    table2 = table_cls.from_df(df.set_index(id_col))
    assert table2 == table


_VALID_TABLE_ROWS = {
    ObservableTable: {
        C.OBSERVABLE_ID: "obs1",
        C.OBSERVABLE_FORMULA: "x",
        C.NOISE_FORMULA: "1",
    },
    ConditionTable: {
        C.CONDITION_ID: "c1",
        C.TARGET_ID: "x",
        C.TARGET_VALUE: "1",
    },
    ExperimentTable: {
        C.EXPERIMENT_ID: "e1",
        C.TIME: 0.0,
        C.CONDITION_ID: "c1",
    },
    MeasurementTable: {
        C.OBSERVABLE_ID: "obs1",
        C.EXPERIMENT_ID: "e1",
        C.TIME: 1.0,
        C.MEASUREMENT: 2.0,
    },
    ParameterTable: {
        C.PARAMETER_ID: "p1",
        C.LOWER_BOUND: 0.0,
        C.UPPER_BOUND: 1.0,
        C.NOMINAL_VALUE: 0.5,
        C.ESTIMATE: "true",
    },
    MappingTable: {
        PETAB_ENTITY_ID: "a",
        MODEL_ENTITY_ID: "1a",
    },
}


@pytest.mark.parametrize(
    "table_cls", _VALID_TABLE_ROWS, ids=lambda cls: cls.__name__
)
def test_from_df_missing_required_columns(table_cls):
    """Missing required columns are reported."""
    row = _VALID_TABLE_ROWS[table_cls]
    assert set(row) == set(table_cls._required_columns)
    df = pd.DataFrame([row])
    table = table_cls.from_df(df)
    assert len(table.elements) == 1
    # required columns may be in the index
    assert table_cls.from_df(df.set_index(df.columns[0])) == table
    assert table_cls.from_df(df.set_index(list(df.columns))) == table
    # a DataFrame without any columns is an empty table
    assert table_cls.from_df(pd.DataFrame()).elements == []

    for column in row:
        with pytest.raises(
            MissingColumnsError, match=f"column.*: {column}\\.$"
        ):
            table_cls.from_df(df.drop(columns=column))

    # whitespace in column names is pointed out
    column = df.columns[-1]
    with pytest.raises(MissingColumnsError, match="whitespace") as exc_info:
        table_cls.from_df(df.rename(columns={column: f"{column} "}))
    assert exc_info.value.table == table_cls.__name__
    assert exc_info.value.missing_columns == [column]
    assert exc_info.value.file is None

    with tempfile.TemporaryDirectory() as tmp_dir:
        df.drop(columns=df.columns[-1]).to_csv(
            Path(tmp_dir, "table.tsv"), sep="\t", index=False
        )
        with pytest.raises(
            MissingColumnsError, match=r"File: .*table\.tsv"
        ) as exc_info:
            table_cls.from_tsv("table.tsv", base_path=tmp_dir)
        assert Path(exc_info.value.file) == Path(tmp_dir, "table.tsv")


@pytest.mark.filterwarnings(
    "ignore:.*Parameter scales are not supported in PEtab v2.*:UserWarning"
)
def test_problem_to_files_round_trip_columns():
    """Saving and reloading a problem must not add columns."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        petab1to2(example_dir_fujita / "Fujita.yaml", tmp_dir)
        yaml_file = Path(tmp_dir, "Fujita.yaml")
        problem = Problem.from_yaml(yaml_file)

        def get_columns(p: Problem):
            return {
                name: set(getattr(p, name).columns)
                | set(filter(None, getattr(p, name).index.names))
                for name in (
                    "parameter_df",
                    "measurement_df",
                    "observable_df",
                    "condition_df",
                    "experiment_df",
                )
            }

        expected = get_columns(problem)
        for i in range(2):
            out_dir = Path(tmp_dir, f"round{i}")
            problem.to_files(out_dir)
            problem = Problem.from_yaml(out_dir / yaml_file.name)
            assert get_columns(problem) == expected
            for cols in expected.values():
                assert not cols & {"index", "level_0"}


@pytest.mark.filterwarnings(
    "ignore:.*Parameter scales are not supported in PEtab v2.*:UserWarning"
)
def test_assert_valid():
    problem = petab1to2(example_dir_fujita / "Fujita.yaml")
    problem.assert_valid()
    problem.observable_tables[0] = ObservableTable()
    with pytest.raises(
        AssertionError, match="not defined in the observable table"
    ):
        problem.assert_valid()


def test_experiment_add_periods():
    """Test operators for Experiment"""
    exp = Experiment(id="exp1")
    assert exp.periods == []

    p1 = ExperimentPeriod(time=0, condition_ids=["p1"])
    p2 = ExperimentPeriod(time=1, condition_ids=["p2"])
    p3 = ExperimentPeriod(time=2, condition_ids=["p3"])
    exp += p1
    exp += p2

    assert exp.periods == [p1, p2]

    exp2 = exp + p3
    assert exp2.periods == [p1, p2, p3]
    assert exp.periods == [p1, p2]

    # extra fields are kept, but not shared
    exp.label = "a"
    exp3 = exp + p3
    assert exp3.label == "a"
    exp3.label = "b"
    assert exp.label == "a"


def test_warn_dropped_period_extras():
    """Dropping periods with non-missing extra fields is warned about."""
    from petab.v2.core import _warn_dropped_period_extras

    p0 = ExperimentPeriod(time=0, label="a")
    p1 = ExperimentPeriod(time=1, label=np.nan)
    p2 = ExperimentPeriod(time=2)
    p3 = ExperimentPeriod(time=3, label="")
    exp = Experiment(id="e1", periods=[p0, p1, p2, p3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_dropped_period_extras(exp, [p0], "reason", stacklevel=1)
    with pytest.warns(UserWarning, match=r"at \[0.0\] are removed \(why\)"):
        _warn_dropped_period_extras(exp, [p1], "why", stacklevel=1)


def test_condition_add_changes():
    """Test operators for Condition"""
    c1 = Change(target_id="k1", target_value=1)
    c2 = Change(target_id="k2", target_value=2)
    cond = Condition(id="c1", changes=[c1], label="a")

    cond2 = cond + c2
    assert cond2.changes == [c1, c2]
    assert cond.changes == [c1]
    # extra fields are kept, but not shared
    assert cond2.label == "a"
    cond2.label = "b"
    assert cond.label == "a"

    cond += c2
    assert cond.changes == [c1, c2]
    assert cond.label == "a"


def test_condition_table_add_changes():
    condition_table = ConditionTable()
    assert condition_table.conditions == []

    c1 = Condition(
        id="condition1",
        changes=[Change(target_id="k1", target_value=1)],
    )
    c2 = Condition(
        id="condition2",
        changes=[Change(target_id="k2", target_value=sp.sympify("2 * x"))],
    )

    condition_table += c1
    condition_table += c2

    assert condition_table.conditions == [c1, c2]


def test_measurments():
    Measurement(
        observable_id="obs1", time=1, experiment_id="exp1", measurement=1
    )
    Measurement(
        observable_id="obs1", time="1", experiment_id="exp1", measurement="1"
    )
    Measurement(
        observable_id="obs1", time="inf", experiment_id="exp1", measurement="1"
    )

    Measurement(
        observable_id="obs1",
        time=1,
        experiment_id="exp1",
        measurement=1,
        observable_parameters=["p1"],
        noise_parameters=["n1"],
    )

    Measurement(
        observable_id="obs1",
        time=1,
        experiment_id="exp1",
        measurement=1,
        observable_parameters=[1],
        noise_parameters=[2],
    )

    Measurement(
        observable_id="obs1",
        time=1,
        experiment_id="exp1",
        measurement=1,
        observable_parameters=[sp.sympify("x ** y")],
        noise_parameters=[sp.sympify("x ** y")],
    )

    assert (
        Measurement(
            observable_id="obs1",
            time=1,
            experiment_id="exp1",
            measurement=1,
            non_petab=1,
        ).non_petab
        == 1
    )

    with pytest.raises(ValidationError, match="got -inf"):
        Measurement(
            observable_id="obs1",
            time="-inf",
            experiment_id="exp1",
            measurement=1,
        )

    with pytest.raises(ValidationError, match="Invalid ID"):
        Measurement(
            observable_id="1_obs", time=1, experiment_id="exp1", measurement=1
        )

    with pytest.raises(ValidationError, match="Invalid ID"):
        Measurement(
            observable_id="obs", time=1, experiment_id=" exp1", measurement=1
        )


def test_observable():
    Observable(id="obs1", formula=x + y, noiseFormula=1)
    Observable(id="obs1", formula="x + y", noise_formula="x + y")
    Observable(id="obs1", formula=1, noise_formula=2)
    Observable(
        id="obs1",
        formula="x + y",
        noise_formula="x + y",
        observable_parameters=["p1"],
        noise_parameters=["n1"],
    )
    Observable(
        id="obs1",
        formula=sp.sympify("x + y"),
        noise_formula=sp.sympify("x + y"),
        observable_parameters=[sp.Symbol("p1")],
        noise_parameters=[sp.Symbol("n1")],
    )
    assert (
        Observable(
            id="obs1",
            formula="x + y",
            noise_formula="x + y",
            non_petab=1,
        ).non_petab
        == 1
    )

    o = Observable(id="obs1", formula=x + y, noise_formula=1)
    assert o.observable_placeholders == []
    assert o.noise_placeholders == []

    o = Observable(
        id="obs1",
        formula="observableParameter1_obs1",
        noise_formula="noiseParameter1_obs1",
        observable_placeholders="observableParameter1_obs1",
        noise_placeholders="noiseParameter1_obs1",
    )
    assert o.observable_placeholders == [
        sp.Symbol("observableParameter1_obs1", real=True),
    ]
    assert o.noise_placeholders == [
        sp.Symbol("noiseParameter1_obs1", real=True)
    ]


def test_change():
    Change(target_id="k1", target_value=1)
    Change(target_id="k1", target_value="x * y")

    assert (
        Change(target_id="k1", target_value=x * y, non_petab="foo").non_petab
        == "foo"
    )
    with pytest.raises(ValidationError, match="Invalid ID"):
        Change(target_id="1_k", target_value=x)

    with pytest.raises(ValidationError, match="input_value=None"):
        Change(target_id="k1", target_value=None)


def test_period():
    ExperimentPeriod(time=0)
    ExperimentPeriod(time=1, condition_ids=["p1"])
    ExperimentPeriod(time="-inf", condition_ids=["p1"])

    assert (
        ExperimentPeriod(time="1", condition_id="p1", non_petab=1).non_petab
        == 1
    )

    with pytest.raises(ValidationError, match="got inf"):
        ExperimentPeriod(time="inf", condition_ids=["p1"])

    with pytest.raises(ValidationError, match="Invalid conditionId"):
        ExperimentPeriod(time=1, condition_ids=["1_condition"])

    with pytest.raises(ValidationError, match="type=missing"):
        ExperimentPeriod(condition_ids=["condition"])


def test_parameter():
    Parameter(id="k1", lb=1, ub=2)
    Parameter(id="k1", estimate=False, nominal_value=1)

    assert Parameter(id="k1", lb=1, ub=2, non_petab=1).non_petab == 1

    with pytest.raises(ValidationError, match="Invalid ID"):
        Parameter(id="1_k", lb=1, ub=2)

    with pytest.raises(ValidationError, match="upper"):
        Parameter(id="k1", lb=1)

    with pytest.raises(ValidationError, match="lower"):
        Parameter(id="k1", ub=1)

    with pytest.raises(ValidationError, match="less than"):
        Parameter(id="k1", lb=2, ub=1)

    # infinite bounds
    Parameter(id="k1", lb=-np.inf, ub=np.inf)
    Parameter(id="k1", lb="-inf", ub="inf")
    with pytest.raises(ValidationError, match="lowerBound .* finite or -inf"):
        Parameter(id="k1", lb=np.inf, ub=np.inf)
    with pytest.raises(ValidationError, match="upperBound .* finite or inf"):
        Parameter(id="k1", lb=-np.inf, ub=-np.inf)
    p = Parameter(id="k1", lb=0, ub=1)
    with pytest.raises(ValidationError, match="finite or inf"):
        p.ub = -np.inf

    # NaN float means "not set", but NaN strings are invalid
    assert (
        Parameter(id="k1", lb=0, ub=1, nominal_value=np.nan).nominal_value
        is None
    )
    with pytest.raises(ValidationError, match="nominalValue must not be NaN"):
        Parameter(id="k1", lb=0, ub=1, nominal_value="NaN")
    with pytest.raises(ValidationError, match="must not contain NaN"):
        Parameter(id="k1", lb=0, ub=1, prior_parameters=[0, np.nan])

    assert Parameter(
        id="k1", estimate=True, lb=1, ub=2, prior_parameters=[1, 2]
    ).model_dump() == {
        "id": "k1",
        "name": None,
        "lb": 1.0,
        "ub": 2.0,
        "nominal_value": None,
        "estimate": "true",
        "prior_distribution": "",
        "prior_parameters": "1.0;2.0",
    }
    assert Parameter(
        id="k1", estimate=False, nominal_value="8"
    ).model_dump() == {
        "id": "k1",
        "name": None,
        "lb": None,
        "ub": None,
        "nominal_value": 8.0,
        "estimate": "false",
        "prior_distribution": "",
        "prior_parameters": "",
    }


def test_experiment():
    Experiment(id="experiment1")

    # extra fields allowed
    assert Experiment(id="experiment1", non_petab=1).non_petab == 1

    # ID required
    with pytest.raises(ValidationError, match="Field required"):
        Experiment()

    # valid ID required
    with pytest.raises(ValidationError, match="Invalid ID"):
        Experiment(id="experiment 1")

    periods = [
        ExperimentPeriod(time=C.TIME_PREEQUILIBRATION, condition_ids=["c1"]),
        ExperimentPeriod(time=-1, condition_id="c1"),
        ExperimentPeriod(time=1, condition_id="c1"),
    ]
    e = Experiment(id="experiment1", periods=list(reversed(periods)))

    assert e.has_preequilibration is True

    assert e.sorted_periods == periods
    assert e.periods != periods

    e.sort_periods()
    assert e.periods == periods

    e.periods.pop(0)
    assert e.has_preequilibration is False


def test_experiment_table_extra_columns(tmp_path):
    """Extra columns of the experiment table are kept."""
    df = pd.DataFrame(
        {
            C.EXPERIMENT_ID: ["e2", "e2", "e2", "e2", "e1"],
            C.TIME: [0.0, 10.0, 10.0, 20.0, -np.inf],
            C.CONDITION_ID: ["c1", "c2", "c3", np.nan, "c1"],
            "label": ["a", "b", "b", "c", np.nan],
            "weight": [1, 2, 2, 3, 4],
        }
    )
    table = ExperimentTable.from_df(df)

    # order of first occurrence
    assert [e.id for e in table.experiments] == ["e2", "e1"]
    e2, e1 = table.experiments
    assert [p.condition_ids for p in e2.periods] == [
        ["c1"],
        ["c2", "c3"],
        [],
    ]
    assert [p.model_extra for p in e2.periods] == [
        {"label": "a", "weight": 1},
        {"label": "b", "weight": 2},
        {"label": "c", "weight": 3},
    ]
    # empty values are not stored
    assert e1.periods[0].model_extra == {"weight": 4}
    assert e1.model_extra == {}

    out_df = table.to_df()
    assert list(out_df.columns) == [*df.columns]
    assert out_df["label"].tolist()[:4] == ["a", "b", "b", "c"]
    assert pd.isna(out_df["label"].iloc[4])
    assert out_df["weight"].tolist() == [1, 2, 2, 3, 4]
    assert out_df[C.CONDITION_ID].tolist() == ["c1", "c2", "c3", "", "c1"]
    assert ExperimentTable.from_df(out_df) == table

    table.to_tsv(tmp_path / "experiments.tsv")
    loaded = ExperimentTable.from_tsv(tmp_path / "experiments.tsv")
    assert loaded.experiments == table.experiments

    # empty values are missing values
    df_nan = pd.DataFrame(
        {
            C.EXPERIMENT_ID: ["e1", "e1", "e1", "e1"],
            C.TIME: [0.0, 0.0, 0.0, 5.0],
            C.CONDITION_ID: ["c1", "c2", np.nan, "c3"],
            "label": pd.Series([np.nan] * 4, dtype=object),
        }
    )
    table_nan = ExperimentTable.from_df(df_nan)
    assert [p.model_extra for p in table_nan.experiments[0].periods] == [
        {},
        {},
    ]
    assert "label" not in table_nan.to_df().columns
    # a value given in only some rows of a period applies to the period
    df_nan.loc[1, "label"] = "a"
    table_nan = ExperimentTable.from_df(df_nan)
    assert table_nan.experiments[0].periods[0].label == "a"
    assert table_nan.to_df()["label"].tolist()[:2] == ["a", "a"]
    assert pd.isna(table_nan.to_df()["label"].iloc[2])
    # empty strings are missing values, too
    df_nan.loc[0, "label"] = ""
    assert (
        ExperimentTable.from_df(df_nan).experiments[0].periods[0].label == "a"
    )
    df_nan.loc[0, "label"] = np.nan
    # ... but different non-empty values are an error
    df_nan.loc[2, "label"] = "b"
    with pytest.raises(TableError, match="'label' has different values"):
        ExperimentTable.from_df(df_nan)
    # a value missing for a period does not conflict with a value of the
    #  experiment
    df_nan.loc[[1, 2], "label"] = np.nan
    df_nan.loc[0, "label"] = "a"
    table_nan = ExperimentTable.from_df(df_nan)
    table_nan.experiments[0].label = "a"
    assert table_nan.to_df()["label"].tolist() == ["a"] * 3

    # extra values must be the same within a period
    df.loc[2, "weight"] = 5
    with pytest.raises(
        TableError, match=r"'e2', time 10.0: extra column 'weight'"
    ):
        ExperimentTable.from_df(df)

    # a column named like the `condition_ids` field is rejected
    with pytest.raises(TableError, match="must not contain a column named"):
        ExperimentTable.from_df(
            df.drop(columns="weight").assign(condition_ids="c9")
        )

    # column names must be strings
    df_int_col = df.drop(columns="weight")
    df_int_col[0] = 1
    with pytest.raises(TableError, match=r"must be strings: \[0\]"):
        ExperimentTable.from_df(df_int_col)


def test_experiment_table_extra_fields_to_df():
    """Extra fields of experiments and periods are written."""
    table = ExperimentTable(
        [
            Experiment(
                id="e1",
                periods=[
                    ExperimentPeriod(time=0, condition_ids=["c1", "c2"]),
                    ExperimentPeriod(time=5, label="b"),
                ],
                group="g1",
            ),
        ]
    )
    df = table.to_df()
    assert list(df.columns) == [
        *C.EXPERIMENT_DF_REQUIRED_COLS,
        "group",
        "label",
    ]
    assert df[C.CONDITION_ID].tolist() == ["c1", "c2", ""]
    assert df["group"].tolist() == ["g1", "g1", "g1"]
    assert df["label"].isna().tolist() == [True, True, False]
    assert df["label"].iloc[2] == "b"

    # same value on the experiment and the period is fine
    table.experiments[0].periods[1].group = "g1"
    assert table.to_df()["group"].tolist() == ["g1", "g1", "g1"]

    # conflicting values are an error
    table.experiments[0].periods[1].group = "g2"
    with pytest.raises(ValueError, match="'group' has different values"):
        table.to_df()
    # NaN and "" are missing values
    for missing in (np.nan, ""):
        table.experiments[0].periods[1].group = missing
        assert table.to_df()["group"].tolist() == ["g1", "g1", "g1"]
    del table.experiments[0].periods[1].group

    # extras must not overwrite standard columns
    table.experiments[0].periods[0].conditionId = "c9"
    with pytest.raises(ValueError, match="clash with standard columns"):
        table.to_df()
    del table.experiments[0].periods[0].conditionId
    table.experiments[0].condition_ids = ["c9"]
    with pytest.raises(ValueError, match="clash with standard columns"):
        table.to_df()


def test_condition_table_from_df_condition_id():
    """The condition ID is not stored on the individual changes."""
    conditions = ConditionTable(
        [
            Condition(
                id="c1",
                changes=[Change(target_id="k1", target_value=2.0)],
            )
        ]
    )
    loaded = ConditionTable.from_df(conditions.to_df())
    assert C.CONDITION_ID not in loaded.conditions[0].changes[0].model_extra
    assert loaded == conditions

    # renaming a condition is reflected in the output
    loaded.conditions[0].id = "c2"
    assert loaded.to_df()[CONDITION_ID].tolist() == ["c2"]


@pytest.mark.parametrize(
    "missing", [np.nan, np.float32("nan"), "", None, pd.NA, pd.NaT]
)
def test_missing_values_to_none(missing):
    """Missing values of optional fields are converted to None."""
    m = Measurement(
        model_id=missing,
        observable_id="obs1",
        experiment_id="e1",
        time=1,
        measurement=1,
    )
    assert m.model_id is None


def test_measurement_table_empty_model_id(tmp_path):
    """Empty model IDs are None."""
    tsv_file = tmp_path / "measurements.tsv"
    tsv_file.write_text(
        f"{C.MODEL_ID}\t{OBSERVABLE_ID}\t{C.EXPERIMENT_ID}\t{C.TIME}\t"
        f"{C.MEASUREMENT}\n"
        "m1\tobs1\te1\t0\t1\n"
        "\tobs1\te1\t1\t2\n"
    )
    table = MeasurementTable.from_tsv(tsv_file)
    assert [m.model_id for m in table.measurements] == ["m1", None]

    df = pd.read_csv(tsv_file, sep="\t").convert_dtypes()
    table = MeasurementTable.from_df(df)
    assert [m.model_id for m in table.measurements] == ["m1", None]


# not a reserved keyword, but missing values for pandas by default
NA_LIKE_IDS = ["NA", "NULL", "null", "None"]


@pytest.mark.parametrize("id_", NA_LIKE_IDS)
def test_from_tsv_na_like_ids(tmp_path, id_):
    """Only empty cells are read as missing values."""
    tsv_file = tmp_path / "table.tsv"

    tsv_file.write_text(
        f"{PARAMETER_ID}\t{C.ESTIMATE}\t{C.LOWER_BOUND}\t{C.UPPER_BOUND}\t"
        f"{C.NOMINAL_VALUE}\n"
        f"{id_}\tfalse\t\t\t6.022e23\n"
    )
    table = ParameterTable.from_tsv(tsv_file)
    assert [p.id for p in table.parameters] == [id_]
    assert table.parameters[0].lb is None

    tsv_file.write_text(
        f"{CONDITION_ID}\t{C.TARGET_ID}\t{C.TARGET_VALUE}\n"
        f"c1\tx\t{id_}\n"
        f"c1\ty\t2 * {id_}\n"
    )
    table = ConditionTable.from_tsv(tsv_file)
    symbol = sp.Symbol(id_, real=True)
    changes = table.conditions[0].changes
    assert changes[0].target_value == symbol
    assert changes[1].target_value.free_symbols == {symbol}

    tsv_file.write_text(
        f"{OBSERVABLE_ID}\t{C.EXPERIMENT_ID}\t{C.TIME}\t{C.MEASUREMENT}\t"
        f"{C.NOISE_PARAMETERS}\n"
        f"obs1\te1\t0\t1\t{id_}\n"
    )
    table = MeasurementTable.from_tsv(tsv_file)
    assert table.measurements[0].noise_parameters == [
        sp.Symbol(id_, real=True)
    ]

    tsv_file.write_text(
        f"{C.EXPERIMENT_ID}\t{C.TIME}\t{CONDITION_ID}\ne1\t0\t{id_}\n"
    )
    table = ExperimentTable.from_tsv(tsv_file)
    assert table.experiments[0].periods[0].condition_ids == [id_]


@pytest.mark.parametrize("nan", ["NaN", "nan"])
def test_from_tsv_nan_strings(tmp_path, nan):
    """NaN is not a valid value in any PEtab v2 table cell."""
    tsv_file = tmp_path / "table.tsv"

    for nominal_value, prior in ((nan, "\t"), ("1", f"normal\t0;{nan}")):
        tsv_file.write_text(
            f"{PARAMETER_ID}\t{C.ESTIMATE}\t{C.LOWER_BOUND}\t"
            f"{C.UPPER_BOUND}\t{C.NOMINAL_VALUE}\t{C.PRIOR_DISTRIBUTION}\t"
            f"{C.PRIOR_PARAMETERS}\n"
            f"p1\tfalse\t\t\t{nominal_value}\t{prior}\n"
        )
        with pytest.raises(ValidationError, match="must not .*NaN"):
            ParameterTable.from_tsv(tsv_file)

    tsv_file.write_text(
        f"{CONDITION_ID}\t{C.TARGET_ID}\t{C.TARGET_VALUE}\nc1\tx\t{nan}\n"
    )
    with pytest.raises(ValidationError, match="reserved"):
        ConditionTable.from_tsv(tsv_file)

    tsv_file.write_text(
        f"{OBSERVABLE_ID}\t{C.EXPERIMENT_ID}\t{C.TIME}\t{C.MEASUREMENT}\t"
        f"{C.NOISE_PARAMETERS}\n"
        f"obs1\te1\t0\t1\t{nan}\n"
    )
    with pytest.raises(ValidationError, match="reserved"):
        MeasurementTable.from_tsv(tsv_file)


@pytest.mark.parametrize("id_", NA_LIKE_IDS)
def test_get_df_na_like_ids(tmp_path, id_):
    """Only empty cells are read as missing values."""
    tsv_file = tmp_path / "table.tsv"

    tsv_file.write_text(f"{CONDITION_ID}\t{C.TARGET_ID}\nc1\t{id_}\nc2\t\n")
    df = petab.get_condition_df(tsv_file)
    assert df[C.TARGET_ID].iloc[0] == id_
    assert pd.isna(df[C.TARGET_ID].iloc[1])

    tsv_file.write_text(f"{C.EXPERIMENT_ID}\t{CONDITION_ID}\ne1\t{id_}\n")
    assert petab.get_experiment_df(tsv_file)[CONDITION_ID].iloc[0] == id_

    tsv_file.write_text(
        f"{C.PETAB_ENTITY_ID}\t{C.MODEL_ENTITY_ID}\n{id_}\tx\n"
    )
    assert petab.get_mapping_df(tsv_file).index[0] == id_


def test_condition_table_from_df_order_and_types():
    """Conditions are in order of first occurrence, with all their changes,
    and equal values of different types are sympified as without caching."""
    df = pd.DataFrame(
        {
            CONDITION_ID: ["c2", "c1", "c2", "c1"],
            TARGET_ID: ["k1", "k1", "k2", "k2"],
            TARGET_VALUE: pd.Series([2, 2.0, 2.0, 2], dtype=object),
        }
    )
    conditions = ConditionTable.from_df(df)
    assert [
        (c.id, [(ch.target_id, type(ch.target_value)) for ch in c.changes])
        for c in conditions.conditions
    ] == [
        ("c2", [("k1", sp.Integer), ("k2", sp.Float)]),
        ("c1", [("k1", sp.Float), ("k2", sp.Integer)]),
    ]

    # invalid IDs are still reported
    df.loc[0, TARGET_ID] = "1k"
    with pytest.raises(ValidationError, match="1k"):
        ConditionTable.from_df(df)


def test_measurement_table_from_df_nullable_dtypes():
    """Missing values in nullable columns are treated as empty."""
    df = pd.DataFrame(
        {
            OBSERVABLE_ID: ["obs1", "obs1"],
            C.EXPERIMENT_ID: ["e1", "e1"],
            C.TIME: [0.0, 1.0],
            C.MEASUREMENT: [1.0, 2.0],
            C.NOISE_PARAMETERS: pd.array([1, pd.NA], dtype="Int64"),
        }
    ).convert_dtypes()
    measurements = MeasurementTable.from_df(df).measurements
    assert [m.noise_parameters for m in measurements] == [[sp.Integer(1)], []]


def test_from_df_malformed_columns():
    """Duplicate columns are rejected, rows without columns are not lost."""
    df = pd.DataFrame(
        [["p1", 0.0, 10.0, 1.0, True, 0.0]],
        columns=[
            C.PARAMETER_ID,
            C.LOWER_BOUND,
            C.UPPER_BOUND,
            C.NOMINAL_VALUE,
            C.ESTIMATE,
            C.LOWER_BOUND,
        ],
    )
    with pytest.raises(ValueError, match=f"Duplicate column.*{C.LOWER_BOUND}"):
        ParameterTable.from_df(df)

    with pytest.raises(MissingColumnsError, match=C.PARAMETER_ID):
        ParameterTable.from_df(pd.DataFrame(index=[0, 1]))


@pytest.mark.parametrize("empty_id", [np.nan, None, ""])
def test_empty_condition_and_experiment_ids(empty_id):
    """Rows with empty condition or experiment IDs raise an error."""
    condition_df = pd.DataFrame(
        {
            CONDITION_ID: ["c1", empty_id, empty_id],
            TARGET_ID: ["k1", "k2", "k3"],
            TARGET_VALUE: [1.0, 2.0, 3.0],
        }
    )
    experiment_df = pd.DataFrame(
        {
            C.EXPERIMENT_ID: ["e1", empty_id, empty_id],
            C.TIME: [0.0, 0.0, 0.0],
            CONDITION_ID: ["c1", "c1", "c1"],
        }
    )
    with pytest.raises(
        EmptyIdError,
        match=rf"ConditionTable has 2 row\(s\) with empty {CONDITION_ID}\.",
    ):
        ConditionTable.from_df(condition_df)
    with pytest.raises(
        EmptyIdError,
        match=rf"ExperimentTable has 2 row\(s\) with empty "
        rf"{C.EXPERIMENT_ID}\.",
    ):
        ExperimentTable.from_df(experiment_df)

    # valid rows only
    assert (
        ConditionTable.from_df(condition_df.iloc[:1]).conditions[0].id == "c1"
    )
    assert (
        ExperimentTable.from_df(experiment_df.iloc[:1]).experiments[0].id
        == "e1"
    )


def test_condition_table():
    assert ConditionTable().free_symbols == set()

    assert (
        ConditionTable(
            [
                Condition(
                    id="condition1",
                    changes=[Change(target_id="k1", target_value="true")],
                )
            ]
        ).free_symbols
        == set()
    )

    assert ConditionTable(
        [
            Condition(
                id="condition1",
                changes=[Change(target_id="k1", target_value=x / y)],
            )
        ]
    ).free_symbols == {x, y}


def test_observable_table_free_symbols():
    assert ObservableTable().free_symbols == set()

    assert ObservableTable(
        [Observable(id="obs1", formula=x, noise_formula=y)]
    ).free_symbols == {x, y}


def test_to_df_math_expressions():
    """Expressions are written in PEtab syntax and without precision loss.

    Previously, floats were written with only 15 significant digits.
    """
    conditions = ConditionTable(
        [
            Condition(
                id="c1",
                changes=[
                    Change(target_id="k1", target_value="k2 ^ 2"),
                    Change(
                        target_id="k3",
                        target_value="piecewise(1, k2 > 0 && k2 < 2, 0)",
                    ),
                ],
            )
        ]
    )
    df = conditions.to_df()
    assert df[TARGET_VALUE].tolist() == [
        "k2 ^ 2",
        "piecewise(1, (k2 < 2) && (k2 > 0), 0)",
    ]
    assert_frame_equal(ConditionTable.from_df(df).to_df(), df)

    measurements = MeasurementTable(
        [
            Measurement(
                observable_id="obs1",
                time=1,
                experiment_id="exp1",
                measurement=1,
                observable_parameters="x ^ y;p1",
                noise_parameters=2 / 3,
            )
        ]
    )
    df = measurements.to_df()
    assert df[C.OBSERVABLE_PARAMETERS].tolist() == ["x ^ y;p1"]
    # full double precision, not str(sp.Float(2 / 3)) == "0.666666666666667"
    assert df[C.NOISE_PARAMETERS].tolist() == ["0.6666666666666666"]


def test_load_remote():
    """Test loading remote files"""
    from jsonschema.exceptions import ValidationError

    yaml_url = (
        "https://cdn.jsdelivr.net/gh/PEtab-dev/petab_test_suite"
        "@main/petabtests/cases/v2.0.0/sbml/0010/_0010.yaml"
    )

    try:
        petab_problem = Problem.from_yaml(yaml_url)

        assert (
            petab_problem.measurement_df is not None
            and not petab_problem.measurement_df.empty
        )

        assert petab_problem.validate() == []
    except ValidationError:
        # FIXME: Until v2 is finalized, the format of the tests will often be
        # out of sync with the schema.
        # Ignore validation errors for now.
        pass


def test_auto_upgrade():
    yaml_url = (
        "https://cdn.jsdelivr.net/gh/PEtab-dev/petab_test_suite"
        "@main/petabtests/cases/v1.0.0/sbml/0001/_0001.yaml"
    )
    problem = Problem.from_yaml(yaml_url)
    # TODO check something specifically different in a v2 problem
    assert isinstance(problem, Problem)


def test_problem_from_yaml_multiple_files():
    """Test loading PEtab version 2 yaml with multiple condition / measurement
    / observable files
    """
    yaml_config = """
    format_version: 2.0.0
    model_files:
        model1:
            location: model1.xml
            language: sbml
        model2:
            location: model2.xml
            language: sbml
    parameter_files: [parameters1.tsv, parameters2.tsv]
    condition_files: [conditions1.tsv, conditions2.tsv]
    measurement_files: [measurements1.tsv, measurements2.tsv]
    observable_files: [observables1.tsv, observables2.tsv]
    experiment_files: [experiments1.tsv, experiments2.tsv]
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = Path(tmpdir, "problem.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_config)

        for i in (1, 2):
            SbmlModel.from_antimony("a = 1;").to_file(
                Path(tmpdir, f"model{i}.xml")
            )

            problem = Problem()
            problem.add_condition(f"condition{i}", parameter1=i)
            petab.write_condition_df(
                problem.condition_df, Path(tmpdir, f"conditions{i}.tsv")
            )

            problem.add_experiment(f"experiment{i}", 0, f"condition{i}")
            petab.write_experiment_df(
                problem.experiment_df, Path(tmpdir, f"experiments{i}.tsv")
            )

            problem.add_measurement(
                f"observable{i}",
                experiment_id=f"experiment{i}",
                time=1,
                measurement=1,
            )
            petab.write_measurement_df(
                problem.measurement_df, Path(tmpdir, f"measurements{i}.tsv")
            )

            problem.add_observable(f"observable{i}", 1, 1)
            petab.write_observable_df(
                problem.observable_df, Path(tmpdir, f"observables{i}.tsv")
            )
            problem.add_parameter(f"parameter{i}", False, nominal_value=i)
            petab.write_parameter_df(
                problem.parameter_df, Path(tmpdir, f"parameters{i}.tsv")
            )

        petab_problem1 = petab.Problem.from_yaml(yaml_path)

        # test that we can load the problem from a dict with a custom base path
        yaml_config = petab.load_yaml(yaml_path)
        petab_problem2 = petab.Problem.from_yaml(yaml_config, base_path=tmpdir)

        # test that we can save the problem to a new directory
        with tempfile.TemporaryDirectory() as tmpdir2:
            petab_problem1.to_files(tmpdir2)
            # check the same files are created
            assert {
                file.relative_to(tmpdir) for file in Path(tmpdir).iterdir()
            } == {
                file.relative_to(tmpdir2) for file in Path(tmpdir2).iterdir()
            }
            petab_problem3 = petab.Problem.from_yaml(
                Path(tmpdir2, "problem.yaml")
            )

        for petab_problem in (petab_problem1, petab_problem2, petab_problem3):
            assert len(petab_problem.models) == 2
            assert petab_problem.measurement_df.shape[0] == 2
            assert petab_problem.observable_df.shape[0] == 2
            assert petab_problem.condition_df.shape[0] == 2
            assert petab_problem.experiment_df.shape[0] == 2


def test_modify_problem():
    """Test modifying a problem via the API."""
    problem = Problem()
    problem.add_condition("condition1", parameter1=1)
    problem.add_condition("condition2", parameter2=2)

    exp_condition_df = pd.DataFrame(
        data={
            CONDITION_ID: ["condition1", "condition2"],
            TARGET_ID: ["parameter1", "parameter2"],
            TARGET_VALUE: [1.0, 2.0],
        }
    )
    assert_frame_equal(
        problem.condition_df, exp_condition_df, check_dtype=False
    )

    problem.add_observable("observable1", "1", noise_formula=1)
    problem.add_observable("observable2", "2", noise_formula=2.2)

    exp_observable_df = pd.DataFrame(
        data={
            OBSERVABLE_ID: ["observable1", "observable2"],
            OBSERVABLE_FORMULA: [1, 2],
            NOISE_FORMULA: [1, 2.2],
        }
    ).set_index([OBSERVABLE_ID])
    assert_frame_equal(
        problem.observable_df[[OBSERVABLE_FORMULA, NOISE_FORMULA]].map(
            lambda x: float(x) if x != "" else None
        ),
        exp_observable_df,
        check_dtype=False,
    )

    problem.add_parameter("parameter1", True, 0, lb=1, ub=2)
    problem.add_parameter("parameter2", False, 2)

    exp_parameter_df = pd.DataFrame(
        data={
            PARAMETER_ID: ["parameter1", "parameter2"],
            ESTIMATE: ["true", "false"],
            NOMINAL_VALUE: [0.0, 2.0],
            LOWER_BOUND: [1.0, np.nan],
            UPPER_BOUND: [2.0, np.nan],
        }
    ).set_index([PARAMETER_ID])
    assert_frame_equal(
        problem.parameter_df[
            [ESTIMATE, NOMINAL_VALUE, LOWER_BOUND, UPPER_BOUND]
        ],
        exp_parameter_df,
        check_dtype=False,
    )

    problem.add_mapping("new_petab_id", "1some_model_entity_id")

    exp_mapping_df = pd.DataFrame(
        data={
            PETAB_ENTITY_ID: ["new_petab_id"],
            MODEL_ENTITY_ID: ["1some_model_entity_id"],
            NAME: [None],
        }
    ).set_index([PETAB_ENTITY_ID])
    assert_frame_equal(problem.mapping_df, exp_mapping_df, check_dtype=False)


def test_sample_startpoint_shape():
    """Test startpoint sampling."""
    problem = Problem()
    problem += Parameter(id="p1", estimate=True, lb=1, ub=2)
    problem += Parameter(
        id="p2",
        estimate=True,
        lb=2,
        ub=3,
        prior_distribution="normal",
        prior_parameters=[2.5, 0.5],
    )
    problem += Parameter(id="p3", estimate=False, nominal_value=1)

    n_starts = 10
    sp = problem.sample_parameter_startpoints(n_starts=n_starts)
    assert sp.shape == (n_starts, 2)


def test_sample_startpoints_ml():
    """Test startpoint sampling for maximum likelihood problems."""
    problem = Problem()
    problem += Parameter(id="p1", estimate=True, lb=1, ub=2)
    problem += Parameter(id="p2", estimate=True, lb=3, ub=4)
    assert problem.has_ml_objective

    sp = problem.sample_parameter_startpoints(n_starts=10)
    assert sp.shape == (10, 2)
    assert np.all((sp[:, 0] >= 1) & (sp[:, 0] <= 2))
    assert np.all((sp[:, 1] >= 3) & (sp[:, 1] <= 4))

    # infinite bounds require a prior for sampling startpoints
    problem += Parameter(id="p3", estimate=True, lb=0, ub=np.inf)
    with pytest.raises(ValueError, match=r"default uniform.*\['p3'\]"):
        problem.get_startpoint_distributions()
    with pytest.raises(ValueError, match=r"missing bounds.*\['p3'\]"):
        problem.sample_parameter_startpoints()
    # ML problem: no priors
    assert problem.get_priors() == {}

    problem["p3"].prior_distribution = C.LOG_NORMAL
    problem["p3"].prior_parameters = [0, 1]
    sp = problem.sample_parameter_startpoints(n_starts=10)
    assert sp.shape == (10, 3)
    assert np.all(sp[:, 2] > 0)

    # missing bounds (bypassing validation) are reported like infinite ones
    problem += Parameter.model_construct(id="p4", estimate=True)
    with pytest.raises(ValueError, match=r"missing bounds.*\['p4'\]"):
        problem.get_startpoint_distributions()


def test_sample_startpoints_no_estimated_parameters():
    """Test startpoint sampling without estimated parameters."""
    problem = Problem()
    problem += Parameter(id="p1", estimate=False, nominal_value=1)
    assert problem.sample_parameter_startpoints(n_starts=5).shape == (5, 0)


def test_get_priors_infinite_bounds():
    """Test that infinite bounds without prior are rejected for MAP
    problems."""
    problem = Problem()
    problem += Parameter(id="p1", estimate=True, lb=-np.inf, ub=np.inf)
    problem += Parameter(
        id="p2",
        estimate=True,
        lb=1,
        ub=2,
        prior_distribution=C.NORMAL,
        prior_parameters=[1.5, 1],
    )
    assert problem.has_map_objective
    with pytest.raises(ValueError, match=r"Proper priors.*\['p1'\]"):
        problem.get_priors()

    problem["p1"].prior_distribution = C.NORMAL
    problem["p1"].prior_parameters = [0, 1]
    assert set(problem.get_priors()) == {"p1", "p2"}


@pytest.mark.parametrize(
    "prior_distribution, prior_parameters, lb, ub",
    [
        (C.NORMAL, [0, 1], -np.inf, np.inf),
        (C.LOG_NORMAL, [0, 1], 0, np.inf),
        (C.EXPONENTIAL, [2], 0, np.inf),
        (C.GAMMA, [2, 1], 0, np.inf),
        (C.CHI_SQUARED, [2], 0, np.inf),
        (C.RAYLEIGH, [1], 0, np.inf),
        (C.LOG_LAPLACE, [0, 1], 0, np.inf),
        (C.CAUCHY, [0, 1], -np.inf, np.inf),
        (C.LAPLACE, [0, 1], -np.inf, np.inf),
    ],
)
def test_prior_truncation_noop_at_domain(
    prior_distribution, prior_parameters, lb, ub
):
    """Bounds matching the prior's domain do not truncate the prior."""
    truncated = Parameter(
        id="p",
        lb=lb,
        ub=ub,
        prior_distribution=prior_distribution,
        prior_parameters=prior_parameters,
    ).prior_dist
    # reference: the same distribution without truncation
    untruncated = type(truncated)(
        *prior_parameters,
        **({"log": True} if prior_distribution.startswith("log-") else {}),
    )

    x = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    np.testing.assert_allclose(truncated.pdf(x), untruncated.pdf(x))
    np.testing.assert_allclose(truncated.cdf(x), untruncated.cdf(x))
    assert np.all(truncated.pdf(x) > 0)


def test_prior_truncation_one_sided_infinite():
    """A finite bound truncates the prior also if the other is infinite."""
    truncated = Parameter(
        id="p",
        lb=1,
        ub=np.inf,
        prior_distribution=C.LOG_NORMAL,
        prior_parameters=[0, 1],
    ).prior_dist
    untruncated = Parameter(
        id="p",
        lb=0,
        ub=np.inf,
        prior_distribution=C.LOG_NORMAL,
        prior_parameters=[0, 1],
    ).prior_dist
    # median of LogNormal(0, 1) is 1, so truncation at 1 doubles the density
    x = np.array([1.5, 2.0, 5.0])
    np.testing.assert_allclose(truncated.pdf(x), 2 * untruncated.pdf(x))
    assert truncated.pdf(0.5) == 0
    assert np.all(truncated.sample(100) >= 1)

    # mirrored: finite upper bound
    truncated = Parameter(
        id="p",
        lb=-np.inf,
        ub=0,
        prior_distribution=C.NORMAL,
        prior_parameters=[0, 1],
    ).prior_dist
    untruncated = Normal(0, 1)
    x = np.array([-2.0, -1.0, -0.5])
    np.testing.assert_allclose(truncated.pdf(x), 2 * untruncated.pdf(x))
    assert truncated.pdf(0.5) == 0
    assert np.all(truncated.sample(100) <= 0)


def test_problem_config_paths():
    """Test handling of URLS and local paths in ProblemConfig."""

    pc = petab.ProblemConfig(
        parameter_files=["https://example.com/params.tsv"],
        condition_files=["conditions.tsv"],
        measurement_files=["measurements.tsv"],
        observable_files=["observables.tsv"],
        experiment_files=["experiments.tsv"],
    )
    assert isinstance(pc.parameter_files[0], AnyUrl)
    assert isinstance(pc.condition_files[0], Path)
    assert isinstance(pc.measurement_files[0], Path)
    assert isinstance(pc.observable_files[0], Path)
    assert isinstance(pc.experiment_files[0], Path)

    # Auto-convert to Path on assignment
    pc.parameter_files = ["foo.tsv"]
    assert isinstance(pc.parameter_files[0], Path)

    # We can't easily intercept mutations to the list:
    #  pc.parameter_files[0] = "foo.tsv"
    #  assert isinstance(pc.parameter_files[0], Path)
    # see also https://github.com/pydantic/pydantic/issues/8575


def test_problem_config_generic_extension():
    """A generic (non-sciml) extension is parsed per the PEtab v2 schema:
    `version` and `required` at the top level, plus arbitrary
    extension-specific keys alongside them."""
    pc = ProblemConfig(
        parameter_files=["parameters.tsv"],
        measurement_files=["measurements.tsv"],
        observable_files=["observables.tsv"],
        extensions={
            "my_ext": {
                "version": "1.0.0",
                "required": False,
                "some_key": "some_value",
            }
        },
    )
    ext = pc.extensions["my_ext"]
    assert isinstance(ext, ExtensionConfig)
    assert ext.version == "1.0.0"
    assert ext.required is False
    assert ext.some_key == "some_value"

    dumped = pc.model_dump(by_alias=True)["extensions"]["my_ext"]
    assert dumped == {
        "version": "1.0.0",
        "required": False,
        "some_key": "some_value",
    }


def test_problem_config_extensions_rejects_non_dict():
    """`extensions` must be a dict keyed by extension ID (see #474) -- a
    list is not a valid PEtab v2 problem configuration."""
    with pytest.raises(ValidationError):
        ProblemConfig(
            parameter_files=["parameters.tsv"],
            measurement_files=["measurements.tsv"],
            observable_files=["observables.tsv"],
            extensions=[{"version": "1.0.0", "required": False}],
        )


def test_problem_config_keys_match_schema():
    """The required/optional YAML keys in `C` match the PEtab v2 schema."""
    from petab.v1.yaml import SCHEMAS, load_yaml

    schema = load_yaml(SCHEMAS[(2, 0)])
    assert set(C.PROBLEM_CONFIG_REQUIRED_KEYS) == set(schema["required"])
    assert set(C.PROBLEM_CONFIG_OPTIONAL_KEYS) == set(
        schema["properties"]
    ) - set(schema["required"])


def test_problem_config_to_yaml_omits_empty_optional(tmp_path):
    """Empty optional entries are not written; empty required ones are."""
    from petab.v1.yaml import load_yaml, validate_yaml_syntax

    pc = ProblemConfig(
        parameter_files=["parameters.tsv"],
        model_files={
            "model": ModelFile(location="model.xml", language="sbml")
        },
        measurement_files=["measurements.tsv"],
    )
    yaml_path = tmp_path / "problem.yaml"
    pc.to_yaml(yaml_path)

    yaml_config = load_yaml(yaml_path)
    assert set(yaml_config) == {
        C.FORMAT_VERSION,
        C.PARAMETER_FILES,
        C.MODEL_FILES,
        C.MEASUREMENT_FILES,
        C.OBSERVABLE_FILES,
    }
    assert yaml_config[C.OBSERVABLE_FILES] == []
    validate_yaml_syntax(yaml_config)
    reloaded = ProblemConfig(**yaml_config, base_path=tmp_path)
    assert reloaded.model_dump() == pc.model_dump()

    # non-empty optional entries are kept
    pc.condition_files = ["conditions.tsv"]
    pc.experiment_files = ["experiments.tsv"]
    pc.mapping_files = ["mapping.tsv"]
    pc.extensions = {"my_ext": {"version": "1.0.0", "required": False}}
    pc.to_yaml(yaml_path)

    yaml_config = load_yaml(yaml_path)
    assert yaml_config[C.CONDITION_FILES] == ["conditions.tsv"]
    assert yaml_config[C.EXPERIMENT_FILES] == ["experiments.tsv"]
    assert yaml_config[C.MAPPING_FILES] == ["mapping.tsv"]
    assert yaml_config[C.EXTENSIONS] == {
        "my_ext": {"version": "1.0.0", "required": False}
    }
    reloaded = ProblemConfig(**yaml_config, base_path=tmp_path)
    assert reloaded.model_dump() == pc.model_dump()


def test_validate_unsupported_extension_severity():
    """libpetab-python doesn't mathematically interpret extensions, so an
    unsupported extension only ever produces a WARNING (that the problem
    can't be fully linted) -- regardless of `required`. Rejecting a problem
    that uses an unsupported `required` extension is up to the consumer
    (e.g. a simulator) that actually interprets it."""
    problem = Problem()
    problem.model = SbmlModel.from_antimony("""
    model m
      species A;
      A = 1;
      k1 = 1;
      R1: A -> ; k1 * A;
    end
    """)
    problem.add_observable("obs_A", "A", noise_formula="1")
    problem.add_parameter(
        "k1", estimate=True, lb=1e-5, ub=1e5, nominal_value=1
    )
    problem.add_measurement("obs_A", time=1, measurement=1, experiment_id="")
    assert problem.validate() == []

    for required in (False, True):
        problem.config = ProblemConfig(
            extensions={"my_ext": {"version": "1.0.0", "required": required}}
        )
        results = problem.validate()
        assert not results.has_errors()
        assert any(
            r.level == ValidationIssueSeverity.WARNING
            and "my_ext" in r.message
            for r in results
        )


def test_get_changes_for_period():
    """Test getting changes for a specific period."""
    problem = Problem()
    ch1 = Change(target_id="target1", target_value=1.0)
    ch2 = Change(target_id="target2", target_value=2.0)
    ch3 = Change(target_id="target3", target_value=3.0)
    cond1 = Condition(id="condition1_1", changes=[ch1])
    cond2 = Condition(id="condition1_2", changes=[ch2])
    cond3 = Condition(id="condition2", changes=[ch3])
    problem += cond1
    problem += cond2
    problem += cond3

    p1 = ExperimentPeriod(
        id="p1", time=0, condition_ids=["condition1_1", "condition1_2"]
    )
    p2 = ExperimentPeriod(id="p2", time=1, condition_ids=["condition2"])
    problem += Experiment(
        id="exp1",
        periods=[p1, p2],
    )
    assert problem.get_changes_for_period(p1) == [ch1, ch2]
    assert problem.get_changes_for_period(p2) == [ch3]


def test_get_measurements_for_experiment():
    """Test getting measurements for an experiment."""
    problem = Problem()
    problem += Condition(
        id="condition1",
        changes=[Change(target_id="target1", target_value=1.0)],
    )
    problem += Condition(
        id="condition2",
        changes=[Change(target_id="target2", target_value=2.0)],
    )

    e1 = Experiment(
        id="exp1",
        periods=[
            ExperimentPeriod(id="p1", time=0, condition_ids=["condition1"]),
        ],
    )
    e2 = Experiment(
        id="exp2",
        periods=[
            ExperimentPeriod(id="p2", time=1, condition_ids=["condition2"]),
        ],
    )
    problem += e1
    problem += e2

    m1 = Measurement(
        observable_id="observable1",
        experiment_id="exp1",
        time=0,
        measurement=10.0,
    )
    m2 = Measurement(
        observable_id="observable2",
        experiment_id="exp1",
        time=1,
        measurement=20.0,
    )
    m3 = Measurement(
        observable_id="observable3",
        experiment_id="exp2",
        time=1,
        measurement=30.0,
    )
    problem += m1
    problem += m2
    problem += m3

    assert problem.get_measurements_for_experiment(e1) == [m1, m2]
    assert problem.get_measurements_for_experiment(e2) == [m3]


def test_generate_path():
    import platform

    from petab._utils import _generate_path as gp

    assert gp("foo") == "foo"
    assert gp(Path("foo")) == "foo"
    assert gp("https://example.com/foo") == "https://example.com/foo"
    assert gp(AnyUrl("https://example.com/foo")) == "https://example.com/foo"

    assert gp("foo", "bar") == str(Path("bar", "foo"))
    assert gp(Path("foo"), "bar") == str(Path("bar", "foo"))
    assert gp(Path("foo"), Path("bar")) == str(Path("bar", "foo"))
    assert (
        gp("bar", AnyUrl("https://example.com/foo"))
        == "https://example.com/foo/bar"
    )
    assert (
        gp("bar", "https://example.com/foo") == "https://example.com/foo/bar"
    )
    assert (
        gp("https://example.com/foo", "https://example.com/bar")
        == "https://example.com/foo"
    )

    if platform.system() == "Windows":
        assert gp(Path("foo"), "c:/bar") == "c:/bar/foo"
        assert gp("c:/foo", "c:/bar") == "c:/foo"
    else:
        assert gp(Path("foo"), "/bar") == "/bar/foo"
        assert gp("/foo", "bar") == "/foo"


def test_petablint_v2(tmpdir):
    """Test that petablint runs on a valid v2 problem without errors."""
    problem = Problem()
    problem.model = SbmlModel.from_antimony("""
    model conversion
      species A, B;
      A = 10;
      B = 0;
      k1 = 1;
      k2 = 0.5;
      R1: A -> B; k1 * A;
      R2: B -> A; k2 * B;
    end
    """)
    problem.add_observable("obs_A", "A", noise_formula="sd_A")
    problem.add_parameter(
        "k1", estimate=True, lb=1e-5, ub=1e5, nominal_value=1
    )
    problem.add_parameter(
        "k2", estimate=True, lb=1e-5, ub=1e5, nominal_value=0.5
    )
    problem.add_parameter(
        "sd_A", estimate=True, lb=0.01, ub=10, nominal_value=1
    )
    problem.add_measurement(
        "obs_A", time=10, measurement=2.5, experiment_id=""
    )
    assert problem.validate() == []

    problem.config = ProblemConfig(filepath="problem.yaml")
    problem.models[0].rel_path = "model.xml"
    problem.parameter_tables[0].rel_path = "parameters.tsv"
    problem.observable_tables[0].rel_path = "observables.tsv"
    problem.measurement_tables[0].rel_path = "measurements.tsv"
    problem.to_files(Path(tmpdir))

    subprocess.run(  # noqa S607
        ["petablint", str(Path(tmpdir, "problem.yaml"))],  # noqa S607
        check=True,
    )

    # warnings are reported, but don't make petablint fail
    problem.add_condition("unused_condition", B=1)
    problem.condition_tables[0].rel_path = "conditions.tsv"
    problem.config.condition_files = ["conditions.tsv"]
    issues = problem.validate()
    assert issues
    assert not issues.has_errors()
    problem.to_files(Path(tmpdir))
    result = subprocess.run(  # noqa S607
        ["petablint", str(Path(tmpdir, "problem.yaml"))],  # noqa S607
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "CheckUnusedConditions" in result.stdout + result.stderr

    # ... unless requested
    result = subprocess.run(  # noqa S607
        [  # noqa: S607
            "petablint",
            "--fail-on-warnings",
            str(Path(tmpdir, "problem.yaml")),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "CheckUnusedConditions" in result.stdout + result.stderr

    # errors make petablint fail
    problem.add_measurement(
        "obs_undefined", time=10, measurement=2.5, experiment_id=""
    )
    assert problem.validate().has_errors()
    problem.to_files(Path(tmpdir))
    result = subprocess.run(  # noqa S607
        ["petablint", str(Path(tmpdir, "problem.yaml"))],  # noqa S607
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1

    # missing required columns are reported without a traceback
    parameter_file = Path(tmpdir, problem.parameter_tables[0].rel_path)
    df = pd.read_csv(parameter_file, sep="\t")
    df.drop(columns=C.ESTIMATE).to_csv(parameter_file, sep="\t", index=False)
    result = subprocess.run(  # noqa S607
        ["petablint", str(Path(tmpdir, "problem.yaml"))],  # noqa S607
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert "ParameterTable is missing required column(s): estimate" in output
    assert "Traceback" not in output

    # empty condition IDs are reported without a traceback
    problem.to_files(Path(tmpdir))
    with open(Path(tmpdir, "conditions.tsv"), "a") as f:
        f.write("\tB\t2\n")
    result = subprocess.run(  # noqa S607
        ["petablint", str(Path(tmpdir, "problem.yaml"))],  # noqa S607
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1
    assert (
        f"ConditionTable has 1 row(s) with empty {CONDITION_ID}. File:"
        in output
    )
    assert "Traceback" not in output


def test_problem_id(tmpdir):
    """Test that the problem ID works as expected."""
    from jsonschema import ValidationError

    def make_yaml(id_line: str) -> str:
        return f"""
        format_version: 2.0.0
        {id_line}
        model_files: {{}}
        parameter_files: []
        observable_files: []
        condition_files: []
        measurement_files: []
        """

    filepath = Path(tmpdir, "problem.yaml")
    with open(filepath, "w") as f:
        f.write(make_yaml("id: my_problem_id"))
    problem = Problem.from_yaml(filepath)
    assert problem.id == "my_problem_id"

    with open(filepath, "w") as f:
        f.write(make_yaml("id: "))
    with pytest.raises(ValidationError):
        Problem.from_yaml(filepath)

    with open(filepath, "w") as f:
        f.write(make_yaml(""))
    problem = Problem.from_yaml(filepath)
    assert problem.id is None


def test_parameter_accessors():  # pylint: disable=W0621
    """
    Test the petab.Problem functions to get parameter values.
    """
    petab_problem = Problem()
    petab_problem += Parameter(
        id="par1", lb=0, ub=100, nominal_value=7, estimate=True
    )
    petab_problem += Parameter(
        id="par2", lb=0.1, ub=100, nominal_value=8, estimate=True
    )
    petab_problem += Parameter(
        id="par3", lb=0.1, ub=200, nominal_value=9, estimate=False
    )

    assert petab_problem.x_ids == ["par1", "par2", "par3"]
    assert petab_problem.x_free_ids == ["par1", "par2"]
    assert petab_problem.x_fixed_ids == ["par3"]
    assert petab_problem.lb == [0, 0.1, 0.1]
    assert petab_problem.ub == [100, 100, 200]
    assert petab_problem.x_nominal == [7, 8, 9]
    assert petab_problem.x_nominal_free == [7, 8]
    assert petab_problem.x_nominal_fixed == [9]

    assert (
        petab_problem.get_x_nominal_dict()
        == petab_problem.get_x_nominal_dict(free=True, fixed=True)
        == {
            "par1": 7,
            "par2": 8,
            "par3": 9,
        }
    )
    assert petab_problem.get_x_nominal_dict(free=True, fixed=False) == {
        "par1": 7,
        "par2": 8,
    }
    assert petab_problem.get_x_nominal_dict(free=False, fixed=True) == {
        "par3": 9,
    }


def test_get_output_parameters():
    """Test Problem.get_output_parameters"""
    petab_problem = Problem()
    assert petab_problem.get_output_parameters() == []

    petab_problem += Parameter(id="p1", lb=0, ub=100, estimate=True)
    petab_problem.models.append(SbmlModel.from_antimony("p2 = 1"))
    assert petab_problem.get_output_parameters() == []

    petab_problem += Observable(
        id="obs1", formula="p1 + p2", noise_formula="p1 * p2"
    )
    assert petab_problem.get_output_parameters() == ["p1"]

    petab_problem += Observable(
        id="obs1",
        formula="p3 + p4",
        noise_formula="p3 * p5",
    )
    assert (
        petab_problem.get_output_parameters()
        == petab_problem.get_output_parameters(observable=True, noise=True)
        == ["p1", "p3", "p4", "p5"]
    )
    assert petab_problem.get_output_parameters(
        observable=True, noise=False
    ) == ["p1", "p3", "p4"]
    assert petab_problem.get_output_parameters(
        observable=False, noise=True
    ) == ["p1", "p3", "p5"]


def test_get_aliases():
    """Identity mappings and empty model IDs are not aliases."""
    problem = Problem()
    # `Max` is reserved in PEtab (case-insensitive), since it is the name of
    #  a math function, so the model entity needs an alias
    problem.add_mapping("max_", "Max")
    problem.add_mapping("a", "a", name="annotation")
    problem.add_mapping("b", None, name="annotation")
    assert problem._get_aliases() == {"max_": "Max"}


def test_get_output_parameters_species_alias():
    """Aliases of species are no output parameters."""
    import pysb

    from petab.v2.models.pysb_model import PySBModel

    pysb_model = pysb.Model("m", _export=False)
    A = pysb.Monomer("A", ["s"], {"s": ["u", "p"]}, _export=False)
    pysb_model.add_component(A)
    problem = Problem()
    problem.model = PySBModel(model=pysb_model, model_id="m")
    problem.add_mapping("A_u", "A(s='u')")
    # not a species
    problem.add_mapping("A_any", "A()")
    problem += Observable(
        id="obs1", formula="A_u + A_any", noise_formula="A_u"
    )
    assert problem.get_output_parameters() == ["A_any"]

    # `Model` subclasses without entity classification (none of the
    #  built-in ones): as before
    def not_implemented(*args, **kwargs):
        raise NotImplementedError

    problem.model._iter_entities = not_implemented
    assert problem.get_output_parameters() == ["A_any", "A_u"]


def test_get_output_parameters_non_quantity_alias():
    """Aliases of non-quantities are output parameters."""
    problem = Problem()
    problem.model = SbmlModel.from_antimony("function f(x)\n x\nend")
    # `sign` is reserved in PEtab, since it is the name of a math function,
    #  so the model entity needs an alias
    problem.model.sbml_model.getFunctionDefinition("f").setId("sign")
    problem.add_mapping("sign_", "sign")
    problem += Observable(id="obs1", formula="sign_", noise_formula="1")
    assert problem.get_output_parameters() == ["sign_"]

    # `Model` subclasses without entity classification (none of the
    #  built-in ones): as before, any SBML element
    def not_implemented(*args, **kwargs):
        raise NotImplementedError

    problem.model._iter_entities = not_implemented
    assert problem.get_output_parameters() == []


def test_get_output_parameters_identity_mapping():
    """Identity mappings don't change what a symbol refers to."""
    import pysb

    from petab.v2.models.pysb_model import PySBModel

    pysb_model = pysb.Model("m", _export=False)
    pysb_model.add_component(pysb.Compartment("C", _export=False))
    problem = Problem()
    problem.model = PySBModel(model=pysb_model, model_id="m")
    # PySB compartments are not allowed in formulas; an identity mapping
    #  doesn't make them an alias that is allowed as a quantity
    problem += Observable(id="obs1", formula="C", noise_formula="1")
    assert problem.get_output_parameters() == ["C"]

    problem.add_mapping("C", "C", name="compartment C")
    assert problem.get_output_parameters() == ["C"]


def test_mapping_validation():
    """Test that invalid mapping entries raise errors."""

    # alias invalid model entity ID
    Mapping(
        petab_id="valid_id",
        model_id=" 1_invalid",
    )

    with pytest.raises(ValidationError, match="Invalid ID"):
        # invalid petab entity ID
        Mapping(
            petab_id="1_invalid",
            model_id="valid_id",
        )

    with pytest.raises(ValidationError, match="Aliasing.*not allowed"):
        # unnecessary aliasing is forbidden
        Mapping(
            petab_id="forbidden_alias_of_valid_id",
            model_id="valid_id",
        )

    # missing model_id is valid (annotation-only entry)
    Mapping(petab_id="valid_id", name="some name")

    # identity mapping is valid
    Mapping(petab_id="valid_id", model_id="valid_id", name="some name")


def test_objective_type():
    """Test that MAP and ML problems are recognized correctly."""
    problem = Problem()
    problem += Parameter(id="par1", lb=0, ub=100, estimate=True)
    assert problem.has_ml_objective is True
    assert problem.has_map_objective is False

    problem += Parameter(
        id="par2",
        lb=0,
        ub=100,
        estimate=True,
        prior_distribution="normal",
        prior_parameters=[50, 10],
    )
    assert problem.has_map_objective is True
    assert problem.has_ml_objective is False


def _two_model_problem() -> Problem:
    """A valid problem with two models that share some parameters."""
    problem = Problem()
    problem.models = [
        SbmlModel.from_antimony(
            "x_A' = k_A - k_deg * x_A; x_A = 0; k_A = 1; k_deg = 0.1",
            model_id="model_A",
        ),
        SbmlModel.from_antimony(
            "x_B' = k_B - k_deg * x_B; x_B = 0; k_B = 1; k_deg = 0.1",
            model_id="model_B",
        ),
    ]
    problem.add_mapping("k_B", "k_B", name="production rate B")
    problem.add_condition("cA", x_A=1)
    problem.add_condition("cB", x_B=2)
    problem.add_experiment("eA", 0, "cA")
    problem.add_experiment("eB", 0, "cB")
    problem.add_observable("obs_A", "x_A", "sigma")
    problem.add_observable("obs_B", "x_B", "sigma")
    for t in (1, 2):
        problem.add_measurement(
            "obs_A",
            experiment_id="eA",
            time=t,
            measurement=t,
            model_id="model_A",
        )
        problem.add_measurement(
            "obs_B",
            experiment_id="eB",
            time=t,
            measurement=t,
            model_id="model_B",
        )
    for parameter_id in ("k_A", "k_B", "k_deg", "sigma"):
        problem.add_parameter(parameter_id, nominal_value=1, lb=0.1, ub=10)
    return problem


def test_split_by_model():
    problem = _two_model_problem()
    sub_problems = problem.split_by_model()

    assert list(sub_problems) == ["model_A", "model_B"]
    for suffix in ("A", "B"):
        sub_problem = sub_problems[f"model_{suffix}"]
        assert sub_problem.models == [problem.models["AB".index(suffix)]]
        assert [c.id for c in sub_problem.conditions] == [f"c{suffix}"]
        assert [e.id for e in sub_problem.experiments] == [f"e{suffix}"]
        assert [o.id for o in sub_problem.observables] == [f"obs_{suffix}"]
        assert {m.observable_id for m in sub_problem.measurements} == {
            f"obs_{suffix}"
        }
        assert len(sub_problem.measurements) == 2
        sub_problem.assert_valid()

    assert sub_problems["model_A"].x_ids == ["k_A", "k_deg", "sigma"]
    assert sub_problems["model_B"].x_ids == ["k_B", "k_deg", "sigma"]
    assert [m.petab_id for m in sub_problems["model_A"].mappings] == []
    assert [m.petab_id for m in sub_problems["model_B"].mappings] == ["k_B"]

    # mappings to non-model entities, e.g., of extensions, are kept
    problem.add_mapping("net1_ps", "net1.parameters")
    for sub_problem in problem.split_by_model().values():
        assert "net1_ps" in {m.petab_id for m in sub_problem.mappings}

    # a measurement without model
    problem.measurements[0].model_id = None
    with pytest.raises(ValueError, match="not assigned"):
        problem.split_by_model()

    # duplicate model IDs
    problem = _two_model_problem()
    problem.models[1].model_id = "model_A"
    with pytest.raises(ValueError, match="unique"):
        problem.split_by_model()


def test_split_by_model_single_model():
    """With one model, measurements don't need a model ID."""
    problem = _two_model_problem().split_by_model()["model_A"]
    for m in problem.measurements:
        m.model_id = None
    sub_problems = problem.split_by_model()
    assert list(sub_problems) == ["model_A"]
    assert len(sub_problems["model_A"].measurements) == 2


def test_validate_multi_model():
    problem = _two_model_problem()
    assert (result := problem.validate()) == [], result
    problem.assert_valid()
    str(problem)

    # parameter not used by any model
    problem.add_parameter("unused", nominal_value=1, lb=0.1, ub=10)
    result = problem.validate()
    assert result.has_errors()
    assert len(result) == 1
    assert "unused" in result[0].message
    assert "not used by any model" in result[0].message

    # ... unless parameter table checks are not requested
    assert problem.validate([CheckUnusedConditions()]) == []

    # missing model ID
    problem = _two_model_problem()
    problem.measurements[0].model_id = None
    result = problem.validate()
    assert result.has_errors()
    assert "does not have a model ID" in result[0].message

    # duplicate model IDs
    problem = _two_model_problem()
    problem.models[1].model_id = "model_A"
    result = problem.validate()
    assert result.has_errors()
    assert "Duplicate model IDs" in result[0].message

    # unknown model ID
    problem = _two_model_problem()
    problem.measurements[0].model_id = "model_C"
    result = problem.validate()
    assert result.has_errors()
    assert "does not match any of the available models" in result[0].message

    # issues found in a single model are labelled with the model ID
    problem = _two_model_problem()
    problem.add_measurement(
        "obs_undefined",
        experiment_id="eB",
        time=1,
        measurement=1,
        model_id="model_B",
    )
    result = problem.validate()
    assert result.has_errors()
    assert any(
        r.message.startswith("Model `model_B`: ")
        and "obs_undefined" in r.message
        for r in result
    ), result

    # unused experiments and conditions are reported
    problem = _two_model_problem()
    problem.add_condition("c_unused", x_A=3)
    problem.add_experiment("e_unused", 0, "cA")
    result = problem.validate()
    assert not result.has_errors()
    assert any("e_unused" in r.message for r in result), result
    assert any("c_unused" in r.message for r in result), result

    # duplicate IDs of entries that the split drops are reported
    problem = _two_model_problem()
    problem.add_condition("c_dup", x_A=3)
    problem.add_condition("c_dup", x_A=4)
    result = problem.validate()
    assert result.has_errors()
    assert any("duplicate IDs: ['c_dup']" in r.message for r in result), result


def _all_columns(df: pd.DataFrame) -> list[str]:
    """Get the column names of a table DataFrame, including the index."""
    if isinstance(df.index, pd.RangeIndex):
        return list(df.columns)
    return [*df.index.names, *df.columns]


def test_table_columns():
    """Test selecting columns when converting tables to DataFrames."""
    observables = ObservableTable(
        [
            Observable(id="obs1", formula="x", noise_formula="1"),
            Observable(
                id="obs2",
                formula="y",
                noise_formula="1",
                noise_distribution="laplace",
            ),
        ]
    )
    estimated = ParameterTable(
        [
            Parameter(id="p1", lb=1, ub=2, name="P1"),
            Parameter(id="p2", lb=1, ub=2),
        ]
    )
    fixed = ParameterTable(
        [Parameter(id="p3", estimate=False, nominal_value=1)]
    )
    measurements = MeasurementTable(
        [Measurement(observable_id="obs1", time=1, measurement=2)]
    )
    tables = [observables, estimated, fixed, measurements]

    for table in tables:
        df = table.to_df(columns="all")
        assert _all_columns(df) == table._standard_columns()

    # Required columns are kept even if empty or at their default
    # (nominalValue, lowerBound, upperBound, experimentId, estimate).
    # noiseDistribution differs from its default in one row.
    expected = [
        [*C.OBSERVABLE_DF_REQUIRED_COLS, C.NOISE_DISTRIBUTION],
        [
            C.PARAMETER_ID,
            C.PARAMETER_NAME,
            *C.PARAMETER_DF_REQUIRED_COLS[1:],
        ],
        C.PARAMETER_DF_REQUIRED_COLS,
        C.MEASUREMENT_DF_REQUIRED_COLS,
    ]
    for mode in ("non_empty", "non_default"):
        for table, exp in zip(tables, expected, strict=True):
            assert _all_columns(table.to_df(columns=mode)) == exp

    # all noise distributions at their default
    observables.observables[1].noise_distribution = "normal"
    assert _all_columns(observables.to_df(columns="non_empty")) == [
        *C.OBSERVABLE_DF_REQUIRED_COLS,
        C.NOISE_DISTRIBUTION,
    ]
    assert (
        _all_columns(observables.to_df(columns="non_default"))
        == C.OBSERVABLE_DF_REQUIRED_COLS
    )


@pytest.mark.parametrize(
    "table_cls,required",
    [
        (ConditionTable, C.CONDITION_DF_REQUIRED_COLS),
        (ExperimentTable, C.EXPERIMENT_DF_REQUIRED_COLS),
        (MeasurementTable, C.MEASUREMENT_DF_REQUIRED_COLS),
        (ObservableTable, C.OBSERVABLE_DF_REQUIRED_COLS),
        (ParameterTable, C.PARAMETER_DF_REQUIRED_COLS),
        (MappingTable, C.MAPPING_DF_REQUIRED_COLS),
    ],
)
def test_empty_table_columns(table_cls, required):
    """Empty tables contain the standard or required columns."""
    table = table_cls()
    df = table.to_df(columns="all")
    assert _all_columns(df) == table._standard_columns()
    for mode in ("non_empty", "non_default"):
        df = table.to_df(columns=mode)
        assert _all_columns(df) == required


def test_options():
    """Test setting options globally and temporarily."""
    problem = Problem()
    problem.add_observable("obs1", "x", noise_formula="1")
    all_cols = list(problem.observable_df.columns)
    assert C.OBSERVABLE_NAME in all_cols

    assert petab.get_options().table_columns == petab.TableColumns.ALL
    with petab.option_context(table_columns="non_default") as options:
        assert options.table_columns == petab.TableColumns.NON_DEFAULT
        assert list(problem.observable_df.columns) == [
            C.OBSERVABLE_FORMULA,
            C.NOISE_FORMULA,
        ]
        # an explicit argument takes precedence
        df = problem.observable_tables[0].to_df(columns="all")
        assert list(df.columns) == all_cols
        # set_options inside a context only applies to that context
        petab.set_options(table_columns="non_empty")
        assert petab.get_options().table_columns == "non_empty"
    assert petab.get_options().table_columns == petab.TableColumns.ALL
    assert list(problem.observable_df.columns) == all_cols

    try:
        petab.set_options(table_columns="non_empty")
        assert petab.get_options().table_columns == "non_empty"
        assert list(problem.observable_df.columns) == [
            C.OBSERVABLE_FORMULA,
            C.NOISE_FORMULA,
            C.NOISE_DISTRIBUTION,
        ]
    finally:
        petab.set_options(table_columns="all")

    with pytest.raises(ValueError):
        petab.set_options(table_columns="invalid")
    assert petab.get_options().table_columns == petab.TableColumns.ALL


@pytest.mark.parametrize(
    "table_cls,content",
    [
        (
            ObservableTable,
            "observableId\tobservableFormula\tnoiseFormula\nobs1\tx\t1\n",
        ),
        (
            ParameterTable,
            (
                "parameterId\tparameterName\tlowerBound\tupperBound\t"
                "nominalValue\testimate\np1\tP1\t0\t10\t1\ttrue\n"
            ),
        ),
        (
            MeasurementTable,
            "observableId\texperimentId\ttime\tmeasurement\nobs1\te1\t0\t1\n",
        ),
        (
            ConditionTable,
            "conditionId\ttargetId\ttargetValue\nc1\tx\t1\n",
        ),
        (
            ExperimentTable,
            "experimentId\ttime\tconditionId\ne1\t0\tc1\n",
        ),
        (
            MappingTable,
            "petabEntityId\tmodelEntityId\np1\t1p\n",
        ),
    ],
)
def test_minimal_table_round_trip(tmp_path, table_cls, content):
    """Writing minimal tables with `non_default` preserves their columns."""
    in_file = tmp_path / "in.tsv"
    in_file.write_text(content)
    out_file = tmp_path / "out.tsv"

    table = table_cls.from_tsv(in_file)
    table.to_tsv(out_file, columns="non_default")

    assert out_file.read_text().split("\n")[0] == content.split("\n")[0]
    assert_frame_equal(table_cls.from_tsv(out_file).to_df(), table.to_df())


def test_problem_to_files_columns(tmp_path):
    """Test selecting columns in `Problem.to_files`."""
    problem = Problem()
    problem.add_observable("obs1", "x", noise_formula="1")
    problem.observable_tables[0].rel_path = "observables.tsv"
    problem.config = ProblemConfig(
        format_version="2.0.0", filepath="problem.yaml"
    )

    problem.to_files(tmp_path, columns="non_default")
    df = pd.read_csv(tmp_path / "observables.tsv", sep="\t")
    assert list(df.columns) == [
        C.OBSERVABLE_ID,
        C.OBSERVABLE_FORMULA,
        C.NOISE_FORMULA,
    ]


def _add_override_x(problem: Problem):
    problem.add_observable(
        "o",
        "observableParameter1_o",
        noise_formula=1,
        observable_placeholders=["observableParameter1_o"],
    )
    problem.add_measurement(
        "o", time=1, measurement=1, observable_parameters=["x"]
    )


def _add_model_x(problem: Problem):
    problem.model = SbmlModel.from_antimony("species x = 1")


@pytest.mark.parametrize(
    "add_x",
    [
        pytest.param(
            lambda p: p.add_parameter("x", False, nominal_value=1),
            id="parameter",
        ),
        pytest.param(
            lambda p: p.add_observable("x", "1", noise_formula=1),
            id="observable",
        ),
        pytest.param(lambda p: p.add_condition("x", k=1), id="condition"),
        pytest.param(lambda p: p.add_experiment("x", 0, ""), id="experiment"),
        pytest.param(lambda p: p.add_mapping("x", "k.1"), id="mapping"),
        pytest.param(lambda p: p.add_condition("c", x=1), id="target_id"),
        pytest.param(
            lambda p: p.add_condition("c", k="2 * x"), id="target_value"
        ),
        pytest.param(
            lambda p: p.add_observable("o", "2 * x", noise_formula=1),
            id="observable_formula",
        ),
        pytest.param(
            lambda p: p.add_observable("o", "1", noise_formula="x"),
            id="noise_formula",
        ),
        pytest.param(_add_override_x, id="override"),
        pytest.param(_add_model_x, id="model_entity"),
    ],
)
def test_get_unused_id(add_x):
    """Test that IDs used anywhere in the problem are avoided."""
    problem = Problem()
    assert problem.get_unused_id("x") == "x"

    add_x(problem)
    assert problem.get_unused_id("x") == "x_1"
    assert problem.get_unused_id("x", exclude={"x_1"}) == "x_2"
    assert problem.get_unused_id("y") == "y"


def test_get_unused_id_invalid():
    """Test that invalid base IDs are rejected."""
    with pytest.raises(ValueError, match="not a valid identifier"):
        Problem().get_unused_id("1x")
    with pytest.raises(ValueError, match="not a valid identifier"):
        Problem().get_unused_id("time")


def test_math_functions_complete():
    """Test that `MATH_FUNCTIONS` matches the functions of the parser."""
    from petab.v1.math.SympyVisitor import (
        _binary_funcs,
        _trig_funcs,
        _unary_funcs,
    )

    supported_functions = (
        {"log", "piecewise"}
        | set(_trig_funcs)
        | set(_unary_funcs)
        | set(_binary_funcs)
    )
    assert C.MATH_FUNCTIONS == supported_functions


_RESERVED_IDS = [
    *("time", "Time", "TRUE", "false", "Inf", "NaN"),
    *("exp", "EXP", "Max", "log", "piecewise", "arccsch", "sign"),
]
_NON_RESERVED_IDS = ["time_", "exp1", "infinity", "t", "log_k", "maximum"]

_ID_CONSTRUCTORS = {
    "parameter": lambda id_: Parameter(
        id=id_, estimate=False, nominal_value=1
    ),
    "observable": lambda id_: Observable(
        id=id_, formula="1", noise_formula="1"
    ),
    "placeholder": lambda id_: Observable(
        id="obs",
        formula="1",
        noise_formula="1",
        observable_placeholders=[id_],
    ),
    "condition": lambda id_: Condition(id=id_, changes=[]),
    "change_target": lambda id_: Change(target_id=id_, target_value=1),
    "experiment": lambda id_: Experiment(id=id_),
    "period_condition": lambda id_: ExperimentPeriod(
        time=0, condition_ids=[id_]
    ),
    "measurement_observable": lambda id_: Measurement(
        observable_id=id_, time=0, measurement=1
    ),
    "measurement_experiment": lambda id_: Measurement(
        observable_id="obs", experiment_id=id_, time=0, measurement=1
    ),
    "measurement_model": lambda id_: Measurement(
        model_id=id_, observable_id="obs", time=0, measurement=1
    ),
    "mapping": lambda id_: Mapping(petab_id=id_, model_id=f" {id_}"),
}


@pytest.mark.parametrize("kind", _ID_CONSTRUCTORS)
def test_reserved_keyword_ids(kind):
    """Test that reserved keywords are rejected as PEtab IDs."""
    construct = _ID_CONSTRUCTORS[kind]
    for id_ in _NON_RESERVED_IDS:
        construct(id_)

    for id_ in _RESERVED_IDS:
        with pytest.raises(ValidationError, match="reserved keyword"):
            construct(id_)


def test_mapping_reserved_model_id():
    """Test that model entities with reserved IDs can be aliased."""
    Mapping(petab_id="t", model_id="time")
    Mapping(petab_id="max_", model_id="Max")
