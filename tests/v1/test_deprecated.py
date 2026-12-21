"""Check that deprecated functionality raises but still works."""

import shutil
import tempfile
import warnings
from pathlib import Path

import pytest

import petab.v1 as petab

from .test_petab import petab_problem  # noqa: F401


def test_to_files_with_sbml_model(petab_problem):  # noqa: F811
    """Test problem.to_files."""
    with tempfile.TemporaryDirectory() as outdir:
        # create target files
        sbml_file = Path(outdir, "model.xml")
        condition_file = Path(outdir, "conditions.tsv")
        measurement_file = Path(outdir, "measurements.tsv")
        parameter_file = Path(outdir, "parameters.tsv")
        observable_file = Path(outdir, "observables.tsv")

        # write contents to files
        with pytest.deprecated_call():
            petab_problem.to_files(
                sbml_file=sbml_file,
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


def test_composite_problem(petab_problem):  # noqa: F811
    """Test that CompositeProblem is deprecated, with the warning attributed
    to the caller."""
    with pytest.deprecated_call(match="CompositeProblem") as record:
        composite_problem = petab.CompositeProblem(
            parameter_df=petab_problem.parameter_df,
            problems=[petab_problem, petab_problem],
        )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert composite_problem.problems == [petab_problem, petab_problem]


def test_composite_problem_from_yaml(tmp_path):
    """Test that CompositeProblem.from_yaml warns once, attributed to the
    caller."""
    fujita_dir = Path(__file__).parents[2] / "doc/example/example_Fujita"
    sub_problem = {
        petab.SBML_FILES: ["Fujita_model.xml"],
        petab.CONDITION_FILES: ["Fujita_experimentalCondition.tsv"],
        petab.MEASUREMENT_FILES: ["Fujita_measurementData.tsv"],
        petab.OBSERVABLE_FILES: ["Fujita_observables.tsv"],
        petab.VISUALIZATION_FILES: [],
    }
    yaml_config = {
        petab.FORMAT_VERSION: 1,
        petab.PARAMETER_FILE: "Fujita_parameters.tsv",
        petab.PROBLEMS: [sub_problem, sub_problem],
    }
    for file_name in [
        yaml_config[petab.PARAMETER_FILE],
        *(f for files in sub_problem.values() for f in files),
    ]:
        shutil.copy(fujita_dir / file_name, tmp_path)
    yaml_file = tmp_path / "problem.yaml"
    petab.write_yaml(yaml_config, yaml_file)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        composite_problem = petab.CompositeProblem.from_yaml(str(yaml_file))

    composite_warnings = [
        w
        for w in record
        if issubclass(w.category, DeprecationWarning)
        and "CompositeProblem" in str(w.message)
    ]
    assert len(composite_warnings) == 1
    assert composite_warnings[0].filename == __file__
    assert len(composite_problem.problems) == 2
