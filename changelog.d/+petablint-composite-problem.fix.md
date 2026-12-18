`petablint` now fails with an error for PEtab v1 problems with multiple models
(multiple entries in `problems`), which it cannot validate. Previously, it
exited successfully without performing any checks
([#677](https://github.com/PEtab-dev/libpetab-python/pull/677))
