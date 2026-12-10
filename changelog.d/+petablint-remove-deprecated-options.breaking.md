`petablint`: removed the deprecated options for validating individual tables
(`-s`/`--sbml`, `-o`/`--observables`, `-m`/`--measurements`,
`-c`/`--conditions`, `-p`/`--parameters`, `--vis`/`--visualizations`) and the
deprecated `-y`/`--yaml` option. Pass the PEtab YAML file as positional
argument instead (`petablint problem.yaml`)
([#TODO](https://github.com/PEtab-dev/libpetab-python/pull/TODO))
