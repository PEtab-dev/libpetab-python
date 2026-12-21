`petab.v1.CompositeProblem` is deprecated. libpetab doesn't support PEtab v1
problems with multiple models (e.g., they can't be validated). Combine them
into a single PEtab problem, or use PEtab v2, which supports multiple models
([#687](https://github.com/PEtab-dev/libpetab-python/pull/687))
