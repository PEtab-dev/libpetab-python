PEtab v2: mapping-table aliases of PySB and BNGL species in observable and
noise formulas are no longer treated as output parameters by
`Problem.get_output_parameters`. So far, validation required them in the
parameter table; such parameter table entries are now reported as extraneous.
Aliases of model entities that are not quantities, such as SBML function
definitions, are output parameters now
([#678](https://github.com/PEtab-dev/libpetab-python/pull/678))
