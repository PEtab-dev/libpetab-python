`petab.v2.Problem.split_by_model` now also keeps parameter table entries
that are not allowed in the parameter table if the part refers to them or
its model defines them. As a result, validation of problems with multiple
models now rejects parameter table entries that are not allowed for one of
the models, e.g., because they are species, assignment rule targets or
condition targets there, also if they are valid parameters for another
model. Such entries are no longer reported as "not used by any model"
([#685](https://github.com/PEtab-dev/libpetab-python/pull/685))
