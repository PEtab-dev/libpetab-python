`petab.v2`: `MissingColumnsError.table` is now the table name, e.g.,
`"parameter"` instead of `"ParameterTable"`. Messages of `MissingColumnsError`,
`EmptyIdError`, and other `ExperimentTable` errors name the table as PEtab v1
messages do, e.g., "Parameter table is missing required column(s): ..."
instead of "ParameterTable is missing required column(s): ..."
([#689](https://github.com/PEtab-dev/libpetab-python/pull/689))
