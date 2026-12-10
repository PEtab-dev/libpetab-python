Removed the deprecated SBML-specific v1 API:
the `sbml_model`, `sbml_reader`, and `sbml_document` arguments of
`petab.v1.Problem` (use `model=SbmlModel(...)` instead) and its
`model_id` argument (ignored unless the removed arguments were passed),
the `sbml_model` argument of `create_parameter_df`,
`get_optimization_to_simulation_parameter_mapping`, and
`get_parameter_mapping_for_condition` (use `model=SbmlModel(...)` instead),
the `sbml_file` argument of `Problem.to_files` (use `model_file` instead),
`Problem.from_files` (use `Problem.from_yaml` instead),
`Problem.get_model_parameters`
(use `petab.v1.sbml.get_model_parameters(problem.sbml_model)` instead),
and `petab.v1.sbml.globalize_parameters`.
To avoid silently shifting positional arguments, all arguments of
`Problem.__init__`, `Problem.to_files`, and `create_parameter_df`, and the
arguments following the removed `sbml_model` argument of the parameter
mapping functions are now keyword-only
([#TODO](https://github.com/PEtab-dev/libpetab-python/pull/TODO))
