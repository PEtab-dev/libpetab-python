Importing `petab.v1.models.pysb_model` or `petab.v1.models.bngl_model`, and
creating a `petab.v1.Problem` with a non-SBML model, now issue a
`DeprecationWarning`. PySB and BNGL models are only supported with PEtab v2
([#TODO](https://github.com/PEtab-dev/libpetab-python/pull/TODO))
