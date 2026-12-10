"""Tests for the ``petablint`` command line tool."""

import collections
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import pytest

from petab import petablint
from petab.petablint import main
from petab.v2.petab1to2 import petab1to2

EXAMPLE_DIR = Path(__file__).parents[1] / "doc" / "example"


@pytest.fixture(autouse=True)
def _no_colorama(monkeypatch):
    """Don't let `main` wrap stdout for the remaining tests."""
    monkeypatch.setattr(petablint, "init_colorama", lambda **kwargs: None)


@pytest.mark.filterwarnings("ignore:Parameter scales:UserWarning")
@pytest.mark.parametrize("version", [1, 2])
def test_petablint_reads_url_once(version, tmp_path, monkeypatch):
    """Each file of a remote problem is fetched only once."""
    yaml_file = tmp_path / "v1" / "Fujita.yaml"
    shutil.copytree(EXAMPLE_DIR / "example_Fujita", yaml_file.parent)
    if version == 2:
        petab1to2(yaml_file, tmp_path / "v2")
        yaml_file = tmp_path / "v2" / "Fujita.yaml"

    fetches = collections.Counter()
    urlopen = urllib.request.urlopen

    def counting_urlopen(url, *args, **kwargs):
        fetches[getattr(url, "full_url", url)] += 1
        return urlopen(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", counting_urlopen)
    monkeypatch.setattr(sys, "argv", ["petablint", yaml_file.as_uri()])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0

    # the YAML file, the model, and the tables
    assert len(fetches) >= 6
    assert yaml_file.as_uri() in fetches
    assert (yaml_file.parent / "Fujita_model.xml").as_uri() in fetches
    assert all(n == 1 for n in fetches.values()), fetches


def test_petablint_missing_file(tmp_path, monkeypatch, caplog):
    """A missing table is reported without a traceback."""
    yaml_file = tmp_path / "v1" / "Fujita.yaml"
    shutil.copytree(EXAMPLE_DIR / "example_Fujita", yaml_file.parent)
    (yaml_file.parent / "Fujita_observables.tsv").unlink()
    monkeypatch.setattr(sys, "argv", ["petablint", str(yaml_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    assert "Failed to load PEtab problem" in caplog.text
    assert "Fujita_observables.tsv" in caplog.text


def test_petablint_malformed_table(tmp_path, monkeypatch, caplog):
    """A table that can't be parsed is reported with its file name."""
    yaml_file = tmp_path / "v1" / "Fujita.yaml"
    shutil.copytree(EXAMPLE_DIR / "example_Fujita", yaml_file.parent)
    (yaml_file.parent / "Fujita_observables.tsv").write_text(
        'observableId\tobservableFormula\n"obs1\tx\n'
    )
    monkeypatch.setattr(sys, "argv", ["petablint", str(yaml_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    assert "Failed to load PEtab problem" in caplog.text
    assert "Fujita_observables.tsv" in caplog.text


@pytest.mark.parametrize(
    "content", [b"", b"Fujita_observables.tsv\n", b"format_version: 1\xff\n"]
)
def test_petablint_invalid_yaml(content, tmp_path, monkeypatch, caplog):
    """An invalid YAML file is reported without a traceback."""
    yaml_file = tmp_path / "problem.yaml"
    yaml_file.write_bytes(content)
    monkeypatch.setattr(sys, "argv", ["petablint", str(yaml_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    assert str(yaml_file) in caplog.text


def test_petablint_composite_missing_file(tmp_path, monkeypatch, caplog):
    """A missing file of a composite problem is reported."""
    import yaml

    yaml_file = tmp_path / "v1" / "Fujita.yaml"
    shutil.copytree(EXAMPLE_DIR / "example_Fujita", yaml_file.parent)
    config = yaml.safe_load(yaml_file.read_text())
    problem2 = dict(config["problems"][0], observable_files=["missing.tsv"])
    config["problems"].append(problem2)
    yaml_file.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["petablint", str(yaml_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    assert "missing.tsv" in caplog.text


@pytest.mark.filterwarnings("ignore:Parameter scales:UserWarning")
@pytest.mark.parametrize("version", [1, 2])
def test_petablint_duplicate_columns(version, tmp_path, monkeypatch, caplog):
    """Duplicate columns are reported directly, naming the table and file."""
    yaml_file = tmp_path / "v1" / "Fujita.yaml"
    shutil.copytree(EXAMPLE_DIR / "example_Fujita", yaml_file.parent)
    if version == 2:
        petab1to2(yaml_file, tmp_path / "v2")
        yaml_file = tmp_path / "v2" / "Fujita.yaml"
    table_file = yaml_file.parent / "Fujita_observables.tsv"
    header, rest = table_file.read_text().split("\n", 1)
    table_file.write_text(f"{header}\tobservableId\n{rest}")
    monkeypatch.setattr(sys, "argv", ["petablint", str(yaml_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
    # the file path may mix path separators on Windows
    assert re.search(
        r"Observable table has duplicate column\(s\): observableId\. "
        rf"File: .*[/\\]v{version}[/\\]Fujita_observables\.tsv$",
        caplog.text,
        re.MULTILINE,
    )
    # reported directly, without re-reading the files to find the culprit
    assert "Failed to load PEtab problem" not in caplog.text
