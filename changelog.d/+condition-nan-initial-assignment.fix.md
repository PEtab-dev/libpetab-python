v1: `NaN` in the condition table now maps a parameter to its initial
assignment, if it has one, instead of its SBML `value` attribute. For
non-numeric initial assignments, the parameter remains unmapped, and
`get_model_for_condition` keeps the initial assignment. A `ValueError` is
raised if such a parameter has a value for only one of the preequilibration
and simulation conditions.
([#656](https://github.com/PEtab-dev/libpetab-python/pull/656))
