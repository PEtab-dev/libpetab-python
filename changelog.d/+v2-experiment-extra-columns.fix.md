`petab.v2.ExperimentTable` now keeps extra columns: they are stored as extra
fields of `ExperimentPeriod` and written back, together with extra fields of
`Experiment`. Previously, they were silently dropped when reading and writing.
Non-empty values of extra columns must be the same in all rows with the same
experiment ID and time; otherwise, `petab.v2.TableError` is raised. Empty
values are treated as missing. Experiments are now kept in the order of the
input instead of being sorted by ID
([#675](https://github.com/PEtab-dev/libpetab-python/pull/675))
