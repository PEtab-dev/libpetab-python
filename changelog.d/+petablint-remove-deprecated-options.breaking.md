`petablint`: removed the deprecated options for validating individual tables
(`-s`/`--sbml`, `-o`/`--observables`, `-m`/`--measurements`,
`-c`/`--conditions`, `-p`/`--parameters`, `--vis`/`--visualizations`) and the
deprecated `-y`/`--yaml` option. Pass the PEtab YAML file as a positional
argument instead (`petablint problem.yaml`)
([#665](https://github.com/PEtab-dev/libpetab-python/pull/665))
