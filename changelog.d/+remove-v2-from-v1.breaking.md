`petab.v1` no longer supports PEtab v2 features: the `petab.v1.mapping`
module, the `mapping_df` arguments of the `petab.v1` functions,
`petab.v1.Problem.mapping_df`, `petab.v1.Problem.extensions_config`, and the
related constants in `petab.v1.C` were removed. The mapping table
functionality is now in `petab.v2.mapping`. `petab.v1.Problem.from_yaml`
raises an error for PEtab v2 YAML files instead of loading them partially
([#524](https://github.com/PEtab-dev/libpetab-python/pull/524))
