`ExperimentsToSbmlConverter` keeps the condition IDs that select PEtab SciML
array data in the converted experiments, so that experiments that differ only
in their array inputs remain distinguishable. `CheckArrayDataFiles` no longer
requires arrays for the reserved `_petab_*` condition IDs added by the
converter, and `CheckInitialChangeSymbols` no longer reports array-data
condition IDs as undefined conditions
([#630](https://github.com/PEtab-dev/libpetab-python/issues/630))
