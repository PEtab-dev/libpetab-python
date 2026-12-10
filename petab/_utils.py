"""Private, version-independent utility functions for PEtab."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from pydantic import AnyUrl, TypeAdapter

PathOrUrlAdapter = TypeAdapter(AnyUrl | Path)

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
    names = pd.Index(list(names))
    return names[names.duplicated()].unique().tolist()


def _tsv_header_duplicates(file: str | Path) -> list[str]:
    """The duplicate column names in the header of a TSV file.

    :func:`pandas.read_csv` renames duplicate columns (e.g., ``x``, ``x.1``),
    so they can't be detected in the resulting DataFrame. Empty column names
    are ignored; pandas renames them to ``Unnamed: <i>``.
    """
    header = pd.read_csv(
        file, sep="\t", header=None, nrows=1, dtype=str, keep_default_na=False
    )
    return _duplicates(name for name in header.iloc[0] if name != "")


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
