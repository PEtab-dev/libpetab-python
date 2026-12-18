"""Private, version-independent utility functions for PEtab."""

from pathlib import Path

import pandas as pd
from pydantic import AnyUrl, TypeAdapter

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
