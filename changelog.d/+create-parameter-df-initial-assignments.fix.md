`petab.v1.create_parameter_df(..., include_optional=True)` no longer includes
parameters whose SBML initial assignment is not closed-form (e.g.,
`k_base + 1`), since a parameter table entry would replace the assignment,
unless they are referenced as overrides in the measurement table or as
values in the condition table. Targets of closed-form initial assignments
(e.g., `2 * 3`) get the value of the assignment as nominal value instead of
the SBML `value` attribute
([#643](https://github.com/PEtab-dev/libpetab-python/pull/643))
