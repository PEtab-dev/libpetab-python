`petab.v1`: The `get_*_df` functions now raise the new
`petab.v1.DuplicateColumnsError` (a `ValueError`) for table files with
duplicate column names, which were previously silently renamed by pandas
(e.g., to `observableId.1`). `petablint` reports this error without a
traceback. `lint_problem` and the `check_*_df` functions now report duplicate
columns in DataFrames. Previously, these checks failed with unrelated errors,
or passed, e.g., for duplicate `conditionName`, `parameterName`, or
condition-table parameter columns
([#670](https://github.com/PEtab-dev/libpetab-python/pull/670))
