PEtab v1 tables: only empty cells, `NaN`, and `nan` are read as missing
values. Before, cells such as `NA`, `null`, or `None` were read as missing
values, too, so, e.g., a parameter ID `NA` silently became `NaN`. Tables that
use other markers for missing values, such as `NA` or `#N/A`, now fail
validation. This also applies to `petab.v2.get_parameter_df`,
`petab.v2.get_measurement_df`, and `petab.v2.get_observable_df`
([#NNN](https://github.com/PEtab-dev/libpetab-python/pull/NNN))
