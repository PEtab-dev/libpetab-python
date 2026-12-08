`ExperimentsToSbmlConverter` keeps the condition IDs that select PEtab SciML
array data in the converted experiments, so that experiments that differ only
in their array inputs remain distinguishable. Periods may now combine such
condition IDs with condition-table conditions, and conditions that both select
array data and have changes are converted instead of being skipped.
`CheckArrayDataFiles` now requires, for each array input, that the first
period of every experiment selects exactly one dataset (or that a global
dataset exists), instead of requiring a dataset for every condition ID of
every first period. Semicolon-delimited dataset names are split into condition
IDs, and the global dataset name `0` is no longer treated as a condition ID.
`CheckInitialChangeSymbols` no longer reports array-data condition IDs as
undefined conditions
([#630](https://github.com/PEtab-dev/libpetab-python/issues/630))
