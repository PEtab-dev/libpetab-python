`petablint` now fails with an error for PEtab v1 problems with multiple models
(multiple entries in `problems`), which libpetab does not validate.
Previously, it exited successfully after only checking that the referenced
files exist. `petab.v1.lint.lint_problem` now raises `NotImplementedError` for
a `petab.v1.CompositeProblem` instead of failing with an `AttributeError`
([#677](https://github.com/PEtab-dev/libpetab-python/pull/677))
