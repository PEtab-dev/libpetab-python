"""Tests for petab._utils."""

import gzip
import urllib.request
from io import BytesIO, StringIO

import pytest

from petab._exceptions import DuplicateColumnsError, TableError
from petab._utils import _read_tsv


@pytest.mark.parametrize(
    "header, duplicates",
    [
        ("a\tb\ta", ["a"]),
        ('a\t"a"', ["a"]),
        ("\ufeffa\ta", ["a"]),
        ("a\ta\tb\tb\ta", ["a", "b"]),
    ],
)
def test_read_tsv_duplicates(header, duplicates, tmp_path):
    """Duplicate columns are reported for all kinds of inputs."""
    content = (
        f"{header}\n" + "\t".join(["1"] * (header.count("\t") + 1)) + "\n"
    )
    file = tmp_path / "table.tsv"
    file.write_text(content, encoding="utf-8")
    gz_file = tmp_path / "table.tsv.gz"
    gz_file.write_bytes(gzip.compress(content.encode()))

    for source, expected_file in [
        (file, str(file)),
        (str(file), str(file)),
        (gz_file, str(gz_file)),
        (file.as_uri(), file.as_uri()),
        (StringIO(content), None),
        (BytesIO(content.encode()), None),
    ]:
        with pytest.raises(DuplicateColumnsError) as exc_info:
            _read_tsv(source, "parameter")
        assert isinstance(exc_info.value, TableError)
        assert isinstance(exc_info.value, ValueError)
        assert exc_info.value.table == "parameter"
        assert exc_info.value.duplicate_columns == duplicates
        assert exc_info.value.file == expected_file
        assert str(exc_info.value).startswith(
            "Parameter table has duplicate column(s): "
            f"{', '.join(duplicates)}."
        )


def test_read_tsv_valid(tmp_path):
    """Valid tables are read as by pandas.read_csv."""
    content = "\ufeffa\ta.1\t\t\tb\n1\t2.5\t\t\tx\n"
    file = tmp_path / "table.tsv.gz"
    file.write_bytes(gzip.compress(content.encode()))
    buffer = StringIO(content)

    for source in [file, buffer, BytesIO(content.encode())]:
        df = _read_tsv(source, "parameter")
        assert list(df.columns) == [
            "a",
            "a.1",
            "Unnamed: 2",
            "Unnamed: 3",
            "b",
        ]
        assert df["a"].tolist() == [1]
        assert df["a.1"].tolist() == [2.5]
        assert df["b"].tolist() == ["x"]
    # the caller's buffer is not closed
    assert not buffer.closed

    # kwargs are passed to read_csv
    df = _read_tsv(StringIO(content), "parameter", dtype=str)
    assert df["a"].tolist() == ["1"]


def test_read_tsv_reads_url_once(tmp_path, monkeypatch):
    """URLs are fetched only once."""
    file = tmp_path / "table.tsv"
    file.write_text("a\tb\n1\t2\n")
    urls = []
    urlopen = urllib.request.urlopen

    def counting_urlopen(url, *args, **kwargs):
        urls.append(url)
        return urlopen(url, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", counting_urlopen)

    df = _read_tsv(file.as_uri(), "parameter")
    assert list(df.columns) == ["a", "b"]
    assert len(urls) == 1


def test_duplicate_columns_error_pickle():
    """DuplicateColumnsError survives pickling, e.g., for multiprocessing."""
    import pickle

    err = DuplicateColumnsError("parameter", ["a"], file="table.tsv")
    restored = pickle.loads(pickle.dumps(err))  # noqa: S301
    assert type(restored) is DuplicateColumnsError
    assert str(restored) == str(err)
    assert (restored.table, restored.duplicate_columns, restored.file) == (
        "parameter",
        ["a"],
        "table.tsv",
    )
