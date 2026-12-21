"""Version-independent PEtab exceptions.

Re-exported by :mod:`petab.v1` and :mod:`petab.v2`.
"""

__all__ = ["DuplicateColumnsError", "TableError"]


class TableError(ValueError):
    """A PEtab table is invalid and cannot be loaded."""


class DuplicateColumnsError(TableError):
    """A PEtab table has duplicate column names.

    :param table: The table name, e.g., ``"parameter"``.
    :param duplicate_columns: The duplicate column names.
    :param file: The table file, if any.
    """

    def __init__(
        self,
        table: str,
        duplicate_columns: list[str],
        file: str | None = None,
    ):
        self.table = table
        self.duplicate_columns = duplicate_columns
        self.file = file
        msg = (
            f"{table.capitalize()} table has duplicate column(s): "
            f"{', '.join(map(str, duplicate_columns))}."
        )
        if file is not None:
            msg += f" File: {file}"
        super().__init__(msg)

    def __reduce__(self):
        # support pickling (e.g., for multiprocessing)
        return type(self), (self.table, self.duplicate_columns, self.file)
