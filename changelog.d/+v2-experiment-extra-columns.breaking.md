`petab.v2.ExperimentTable`: non-empty values of extra columns must now be the
same in all rows with the same experiment ID and time; otherwise,
`petab.v2.TableError` is raised when loading. Previously, extra columns were
dropped
([#675](https://github.com/PEtab-dev/libpetab-python/pull/675))
