v1 validation now rejects condition table columns as values of
`observableParameters` and `noiseParameters`. These values must be parameter
table IDs, but condition table columns must not be in the parameter table
([#672](https://github.com/PEtab-dev/libpetab-python/issues/672))
