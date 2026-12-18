BNGL models are now read via BioNetGen's `BNG2.pl`, which is required to
query them, e.g., for validation. `BNG2.pl` is located via `BNGPATH` or
`PATH`. Model entities are what BNG reads: parameters that BNG treats as
functions (e.g., because they refer to observables) are functions, not
parameters, and are thus no valid condition targets or parameter table
entries. Neither are parameters defined by expressions of other parameters
(e.g., `k2 2*k1`): BNG computes their values again whenever one of these
parameters changes, so they are algebraic entities, even though BNG allows
replacing their expressions by values. Seed species are referred to by
their names in the generated network (e.g., `@c::A(b,s~u)` for
`A(s~u,b)@c`, `$X()` for a fixed `$X`). `BnglModel.is_valid` raises a
`RuntimeError` if `BNG2.pl` is not available or fails for reasons other
than an invalid model. Querying an invalid model raises the new `BngError`.
For such a model, `petablint` and `Problem.validate` report the error
messages of `BNG2.pl`, and they report if `BNG2.pl` or Perl is not available
([#663](https://github.com/PEtab-dev/libpetab-python/pull/663),
[#683](https://github.com/PEtab-dev/libpetab-python/pull/683))
