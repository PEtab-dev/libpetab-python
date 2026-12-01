`ExperimentsToSbmlConverter` no longer creates event assignments for species
that are assignment rule targets when a compartment is resized after the
first period, which resulted in invalid SBML
([#646](https://github.com/PEtab-dev/libpetab-python/issues/646))
