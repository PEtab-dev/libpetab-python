v2 validation now rejects parameter table entries for model entities that
must not be in the parameter table (e.g., species or assignment rule
targets) also if they are used in condition table target values, and
`petab.v2.lint.get_valid_parameters_for_parameter_table` no longer returns
them
([#686](https://github.com/PEtab-dev/libpetab-python/pull/686))
