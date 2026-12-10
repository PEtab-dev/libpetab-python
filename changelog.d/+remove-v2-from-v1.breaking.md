`petab.v1` no longer supports PEtab v2 features. Removed: the
`petab.v1.mapping` module; the `mapping_df` and `extensions_config`
attributes and arguments of `petab.v1.Problem`; the `mapping_df` arguments of
other `petab.v1` functions; the `mapping_file` argument of
`petab.v1.Problem.to_files`; the `mapping_files` argument of
`petab.v1.yaml.create_problem_yaml`; and the related constants in
`petab.v1.C`. The mapping table functionality is now in `petab.v2.mapping`.
`petab.v1.Problem.from_yaml` raises an error for PEtab v2 YAML files, and for
PEtab v1 YAML files with `mapping_files` or `extensions`, instead of loading
them partially
([#524](https://github.com/PEtab-dev/libpetab-python/pull/524))
