v2 validation now rejects `observableParameters` and `noiseParameters` values
that are condition targets or model entities other than parameters (e.g.,
species), and reports why an override value is invalid instead of only
"Missing parameter(s)"
([#679](https://github.com/PEtab-dev/libpetab-python/pull/679))
