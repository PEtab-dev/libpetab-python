Removed the deprecated `_bounds_truncate` argument of `petab.v1.priors.Prior`
and `Prior.from_par_dict`. Priors are always truncated at the parameter
bounds
([#666](https://github.com/PEtab-dev/libpetab-python/pull/666))
