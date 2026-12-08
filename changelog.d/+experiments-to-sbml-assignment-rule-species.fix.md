`ExperimentsToSbmlConverter` no longer creates event assignments for species
that are assignment rule targets when a compartment is resized after the
first period, which resulted in invalid SBML
([#651](https://github.com/PEtab-dev/libpetab-python/pull/651))
