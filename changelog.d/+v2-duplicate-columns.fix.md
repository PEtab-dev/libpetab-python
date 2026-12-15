`petab.v2`: Tables with duplicate column names now raise
`petab.v2.DuplicateColumnsError` when loading, naming the table, the duplicate
columns, and the file. This includes `get_condition_df`, `get_experiment_df`,
and `get_mapping_df`. Previously, duplicates in TSV files were silently
renamed by pandas (e.g., to `conditionId.1`) and kept as extra columns.
Duplicates in DataFrames led to errors that did not name the table or file, or
were silently accepted: with duplicate `conditionId` columns,
`ExperimentTable.from_df` used the column names as condition IDs, and
`HybridizationTable.from_df` used the last of the duplicate columns.
`petablint` reports this error without a traceback
([#669](https://github.com/PEtab-dev/libpetab-python/pull/669))
