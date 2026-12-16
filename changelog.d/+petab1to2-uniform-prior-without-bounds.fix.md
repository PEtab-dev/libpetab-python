`petab1to2` no longer writes invalid `priorParameters` `nan;nan` for
parameters with a uniform prior without prior parameters and without bounds.
Such priors of non-estimated parameters are dropped with a warning; for
estimated parameters, an error is raised
([#681](https://github.com/PEtab-dev/libpetab-python/pull/681))
