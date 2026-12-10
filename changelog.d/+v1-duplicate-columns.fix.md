`petab.v1`: The `get_*_df` functions now raise a `ValueError` for table files
with duplicate column names, which were previously silently renamed by pandas
(e.g., to `observableId.1`). `lint_problem` and the `check_*_df` functions
now report duplicate columns in DataFrames instead of failing with unrelated
errors or exceptions
([#TODO](https://github.com/PEtab-dev/libpetab-python/pull/TODO))
