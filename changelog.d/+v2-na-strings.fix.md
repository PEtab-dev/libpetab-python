PEtab v2 tables: only empty cells are read as missing values. Before, cells
such as `NA`, `null`, `None`, or `NaN` were read as missing values, too, so,
e.g., a parameter `NA` was silently dropped from `noiseParameters` or
rejected with an unrelated error message. `NaN` in `nominalValue` or
`priorParameters` was treated as an empty cell before and is now rejected
([#681](https://github.com/PEtab-dev/libpetab-python/pull/681))
