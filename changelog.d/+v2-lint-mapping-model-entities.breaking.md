PEtab v2 validation: `CheckMappingTable` reports an error for
`modelEntityId`s that are not defined in any model, e.g., PySB species
patterns that are not concrete species or that lack the compartment in a model
with compartments, BNGL species that are not seed species, SBML local
parameters, `time`, or PEtab IDs that are not model entities (use an empty
`modelEntityId` to annotate those). Previously, such aliases were accepted as
condition targets. This check is skipped if any model does not support entity
classification. Identity mappings (`petabEntityId == modelEntityId`) no longer
make an ID a valid condition target. `CheckModelEntityEligibility` now also
checks aliases in the condition and parameter tables
([#678](https://github.com/PEtab-dev/libpetab-python/pull/678))
