"""Private, version-independent utility functions for PEtab."""

import os
from collections.abc import Iterable
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
from pandas.io.common import (
    get_handle,
    is_file_like,
    is_fsspec_url,
    is_url,
)
from pydantic import AnyUrl, TypeAdapter

from ._exceptions import DuplicateColumnsError

PathOrUrlAdapter = TypeAdapter(AnyUrl | Path)

#: Keyword arguments for :func:`pandas.read_csv` for PEtab v1 tables:
#: only empty cells and ``NaN`` / ``nan`` are missing values. pandas'
#: defaults also include, e.g., ``NA`` and ``null``, which are valid IDs.
READ_CSV_NA_KWARGS_V1 = {
    "keep_default_na": False,
    "na_values": ["", "NaN", "nan"],
}

#: Extra keyword arguments for :func:`pandas.read_csv` to ensure lossless
#: float parsing. ``float_precision`` is deprecated in pandas>=3.1,
#: where round-trip parsing is the default.
READ_CSV_FLOAT_KWARGS = (
    {"float_precision": "round_trip"}
    if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1)
    else {}
)


#: Keyword arguments for :func:`pandas.read_csv` for PEtab v2 tables:
#: only empty cells are missing values. pandas' defaults also include, e.g.,
#: ``NA`` and ``null``, which are valid PEtab IDs.
READ_CSV_NA_KWARGS_V2 = {"keep_default_na": False, "na_values": [""]}


def _duplicates(names: Iterable) -> list:
    """The values that occur more than once in ``names``, in order."""
    # pandas' label semantics (e.g., all NaNs are equal), unlike `Counter`
    names = pd.Index(list(names))
    return names[names.duplicated()].unique().tolist()


def _read_tsv(file, table: str, **kwargs) -> pd.DataFrame:
    """Read a PEtab table from a TSV file, rejecting duplicate columns.

    :func:`pandas.read_csv` renames duplicate columns (e.g., ``x``, ``x.1``),
    so they can't be detected in the resulting DataFrame. Therefore, the
    header is parsed separately. Regular local files are read twice; any other
    input (e.g., URLs or buffers) is read into memory once. Empty column names
    are ignored; pandas renames them to ``Unnamed: <i>``.

    :param file: A file path, URL, or buffer, as accepted by
        :func:`pandas.read_csv`.
    :param table: The table name for the error message, e.g., ``"parameter"``.
    :param kwargs: Passed to :func:`pandas.read_csv` for parsing the table,
        but not the header. Options that affect reading the input or locating
        the header (e.g., ``encoding``, ``compression``, ``skiprows``) are not
        supported.
    :raises DuplicateColumnsError: If the header has duplicate column names.
    """

    def check_header(source) -> None:
        header = pd.read_csv(
            source,
            sep="\t",
            header=None,
            nrows=1,
            dtype=str,
            keep_default_na=False,
        )
        if duplicates := _duplicates(
            name for name in header.iloc[0] if name != ""
        ):
            raise DuplicateColumnsError(
                table,
                duplicates,
                file=None if is_file_like(file) else os.fspath(file),
            )

    if (
        isinstance(file, str | os.PathLike)
        and not (is_url(path := os.fspath(file)) or is_fsspec_url(path))
        and os.path.isfile(os.path.expanduser(path))
    ):
        # Regular local file: reading it twice is cheap, and pandas parses
        # paths faster than file objects.
        check_header(file)
        return pd.read_csv(file, sep="\t", **kwargs)

    # URLs (fetched only once), buffers, and non-regular files such as pipes
    with get_handle(
        file, mode="rb", compression="infer", is_text=False
    ) as handles:
        content = handles.handle.read()
    # text buffers (e.g., StringIO) yield str
    to_buffer = StringIO if isinstance(content, str) else BytesIO
    check_header(to_buffer(content))
    return pd.read_csv(to_buffer(content), sep="\t", **kwargs)


def _generate_path(
    file_path: str | Path | AnyUrl,
    base_path: Path | str | AnyUrl | None = None,
) -> str:
    """
    Generate a local path or URL from a file path and an optional base path.

    :return: A string representing the relative or absolute path or URL.
        Absolute if `file_path` or `base_path` is an absolute path or URL,
        relative otherwise.
    """
    if base_path is None:
        return str(file_path)

    file_path = PathOrUrlAdapter.validate_python(file_path)
    if isinstance(file_path, AnyUrl):
        # if URL, this is absolute
        return str(file_path)

    base_path = PathOrUrlAdapter.validate_python(base_path)
    if isinstance(base_path, Path):
        # if file_path is absolute, base_path will be ignored
        return str(base_path / file_path)

    # combine URL parts
    return f"{base_path}/{file_path}"
