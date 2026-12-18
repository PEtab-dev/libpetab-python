For SBML models, `CheckModel` (v2) reports libSBML's error messages, instead
of only "Model is invalid."; libSBML's warnings are still only logged.
If the SBML document of an `SbmlModel` contains no model, e.g., because it
was created from SBML text that could not be parsed, `Problem.validate`
reports libSBML's errors as a critical issue and stops, instead of failing
in the next validation task.
`SbmlModel.is_valid` now runs libSBML's consistency checks on the current
model: previously, after finding an error once, libSBML did not check the
model again, so later changes to the model were not reflected. Errors found
when parsing the SBML file, e.g., invalid attributes, no longer prevent the
consistency checks; they are reported in addition. `SbmlModel.is_valid` no
longer modifies the SBML document's error log or its consistency check
settings
([#684](https://github.com/PEtab-dev/libpetab-python/pull/684))
