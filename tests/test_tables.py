"""Tests for reading PEtab tables from different sources."""

import contextlib
import os
import shutil
import threading
import warnings
from pathlib import Path

import pandas as pd
import pytest

from petab import v1, v2
from petab.v2.petab1to2 import petab1to2

FUJITA_DIR = Path(__file__).parents[1] / "doc" / "example" / "example_Fujita"


@pytest.fixture(scope="module")
def fujita_v2_dir(tmp_path_factory) -> Path:
    """The Fujita example converted to PEtab v2."""
    tmp_path = tmp_path_factory.mktemp("fujita")
    shutil.copytree(FUJITA_DIR, tmp_path / "v1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        petab1to2(tmp_path / "v1" / "Fujita.yaml", tmp_path / "v2")
    return tmp_path / "v2"


def _to_df(table) -> pd.DataFrame:
    return table if isinstance(table, pd.DataFrame) else table.to_df()


_V1_READERS = {
    v1.get_condition_df: "Fujita_experimentalCondition.tsv",
    v1.get_measurement_df: "Fujita_measurementData.tsv",
    v1.get_observable_df: "Fujita_observables.tsv",
    v1.get_parameter_df: "Fujita_parameters.tsv",
    v1.get_visualization_df: "visuSpecs/Fujita_visuSpec_2.tsv",
    v1.get_simulation_df: "Fujita_simulatedData.tsv",
}
_V2_READERS = {
    v2.get_condition_df: "Fujita_experimentalCondition.tsv",
    v2.get_experiment_df: "experiments.tsv",
    v2.ConditionTable.from_tsv: "Fujita_experimentalCondition.tsv",
    v2.ExperimentTable.from_tsv: "experiments.tsv",
    v2.MeasurementTable.from_tsv: "Fujita_measurementData.tsv",
    v2.ObservableTable.from_tsv: "Fujita_observables.tsv",
    v2.ParameterTable.from_tsv: "Fujita_parameters.tsv",
}


def _reader_id(reader) -> str:
    version = "v1" if reader in _V1_READERS else "v2"
    owner = getattr(reader, "__self__", None)
    name = f"{owner.__name__}.{reader.__name__}" if owner else reader.__name__
    return f"{version}.{name}"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires mkfifo")
@pytest.mark.parametrize(
    "reader, file_name",
    [
        pytest.param(reader, file, id=_reader_id(reader))
        for reader, file in [*_V1_READERS.items(), *_V2_READERS.items()]
    ],
)
def test_read_from_pipe(reader, file_name, request, tmp_path):
    """Tables can be read from pipes, which can only be read once."""
    if reader in _V1_READERS:
        file = FUJITA_DIR / file_name
    else:
        file = request.getfixturevalue("fujita_v2_dir") / file_name
    fifo = tmp_path / "table.tsv"
    os.mkfifo(fifo)

    def write():
        with contextlib.suppress(BrokenPipeError), open(fifo, "w") as f:
            f.write(file.read_text())

    result = {}

    def read():
        try:
            result["table"] = reader(fifo)
        except Exception as e:  # noqa: BLE001
            result["error"] = e

    # threads, so that opening the pipe twice blocks a thread, not the test
    threads = [threading.Thread(target=f, daemon=True) for f in (write, read)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads), (
        "reader or writer blocked (pipe opened twice?)"
    )
    if "error" in result:
        raise result["error"]

    pd.testing.assert_frame_equal(
        _to_df(result["table"]), _to_df(reader(file))
    )
