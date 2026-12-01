PEtab v1 validation: invalid `estimate` values and non-numeric
`lowerBound`, `upperBound`, and `nominalValue` values are now reported as
errors naming the affected parameters, instead of crashing `lint_problem`
or passing silently.
Missing bounds of estimated parameters are reported as such, instead of as
`lowerBound` greater than `upperBound`, and bound checks report all
affected parameters.
`estimate` must be the number 0 or 1, or the string `"0"` or `"1"`;
booleans and other strings, such as `"1.0"`, are rejected.
The `estimate` column is now interpreted consistently throughout
`petab.v1`; previously, the string `"1"` was treated as not estimated by,
e.g., `get_optimization_parameters`
([#650](https://github.com/PEtab-dev/libpetab-python/pull/650))
