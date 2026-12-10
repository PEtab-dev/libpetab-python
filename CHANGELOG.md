# PEtab changelog

Changes that are not released yet are collected in
[`changelog.d/`](https://github.com/PEtab-dev/libpetab-python/tree/main/changelog.d).

## 0.11 series

<!-- towncrier release notes start -->

### 0.11.0

**Breaking changes**

General:
* `sympify_petab` returns top-level Boolean expressions as numeric
  expressions, e.g., `x > 0` as `Piecewise((1.0, x > 0), (0.0, True))`
  instead of a relational
  ([#584](https://github.com/PEtab-dev/libpetab-python/pull/584))
* `petab.v1.distributions.Uniform` requires finite limits with `low < high`,
  and `LogUniform` requires `0 < low < high < inf`; otherwise, they raise
  `ValueError`. Consequently, in `petab.v1`, start point sampling for
  parameters with infinite bounds, or with `lowerBound=0` and a log-scaled
  `parameterScaleUniform` prior, fails when creating the `Prior` instead of
  when sampling. In v1 and v2, start points can no longer be sampled for
  estimated parameters with `lowerBound == upperBound` and no prior
  ([#604](https://github.com/PEtab-dev/libpetab-python/pull/604))

Models:
* `petab.v2.models.pysb_model.pattern_from_string` raises `ValueError` for
  unknown monomers, sites, states, or compartments, instead of returning an
  incomplete pattern
  ([#592](https://github.com/PEtab-dev/libpetab-python/pull/592))

PEtab v2:
* Creating tables via `from_df` or `from_tsv` (including the `Problem.*_df`
  setters) raises `petab.v2.MissingColumnsError` if required columns are
  missing, and `petab.v2.EmptyIdError` for rows with an empty condition ID in
  the condition table or an empty experiment ID in the experiment table.
  Previously, missing columns led to unspecific errors or were silently
  accepted (e.g., `estimate`, `experimentId`), and rows with empty IDs were
  silently dropped. Both errors derive from `petab.v2.TableError`;
  `petablint` reports them without a traceback
  ([#610](https://github.com/PEtab-dev/libpetab-python/pull/610),
  [#629](https://github.com/PEtab-dev/libpetab-python/pull/629))
* Reserved keywords (`true`, `false`, `inf`, `nan`, `time`, and PEtab math
  function names; case-insensitive) are rejected as identifiers in the PEtab
  tables, as required by the PEtab v2 specification. Model entities with such
  IDs can still be aliased via the mapping table. The keywords are available
  as `petab.v2.C.RESERVED_KEYWORDS`
  ([#609](https://github.com/PEtab-dev/libpetab-python/pull/609))
* `petab.v2.reparametrize_log` and `petab1to2(reparametrize=...)` replace `0`
  overrides of log-transformed placeholders by `-inf` in the measurement
  table, as allowed by PEtab 2.0 erratum E3, instead of adding a non-estimated
  parameter `negative_infinity`
  ([#633](https://github.com/PEtab-dev/libpetab-python/pull/633))
* `ExperimentsToSbmlConverter` keeps changes that set per-experiment constants
  in the condition table, instead of encoding them as initial assignments with
  a branch per experiment, and creates experiment indicators only for
  experiments with changes encoded in the model. This makes the conversion,
  and the import of the converted model, feasible for problems with many
  experiments. Consumers of the converted problem have to apply all changes of
  the remaining periods, not only the indicators
  ([#579](https://github.com/PEtab-dev/libpetab-python/pull/579))

**Deprecations**

* PySB and BNGL models are only supported with PEtab v2.
  `petab.v1.models.pysb_model`, `petab.v1.models.bngl_model`, and loading
  PySB or BNGL models via `petab.v1` are deprecated; use
  `petab.v2.models.pysb_model` and `petab.v2.models.bngl_model` instead
  ([#622](https://github.com/PEtab-dev/libpetab-python/pull/622))
* `petab.v2.lint.CheckObservablesDoNotShadowModelEntities` is deprecated in
  favor of `CheckGloballyUniqueIds`
  ([#606](https://github.com/PEtab-dev/libpetab-python/pull/606))

**Features**

* PEtab v2 validation: new validation task `CheckUnusedPlaceholders` warns
  about observable and noise placeholders that are not used in the respective
  formulas
  ([#599](https://github.com/PEtab-dev/libpetab-python/pull/599))

**Fixes**

General:
* PEtab math: non-constant Booleans in numeric context, e.g., `1 + (x > 0)`,
  failed with `TypeError`; they are now converted to `1.0` / `0.0`.
  Non-constant numeric expressions in Boolean context (operands of `&&`,
  `||`, `!`, `piecewise` conditions) were treated as always `true`; they are
  now `true` if non-zero, e.g., `!(x + 1)` is parsed to `x + 1 == 0`
  ([#583](https://github.com/PEtab-dev/libpetab-python/pull/583),
  [#584](https://github.com/PEtab-dev/libpetab-python/pull/584))
* Distributions: for truncated distributions, `cdf` returns 0 below and 1
  above the truncation limits instead of values outside [0, 1], `ppf` returns
  NaN for quantiles outside [0, 1], and `pdf` returns NaN instead of 0 for NaN
  input. `pdf`, `cdf` and `ppf` consistently return NumPy scalars for scalar
  input and accept lists. Truncation limits `(-inf, inf)` given as a list, as
  created by `petab.v2.Parameter.prior_dist` for unbounded parameters, are no
  longer treated as truncated
  ([#603](https://github.com/PEtab-dev/libpetab-python/pull/603),
  [#608](https://github.com/PEtab-dev/libpetab-python/pull/608))

Models:
* `PySBModel.is_state_variable`, and thus PEtab v2 validation, no longer
  fails with `KeyError` for PySB species with binding sites; `(state, bond)`
  tuples, `MultiState`, lists of bonds, and complex-level compartments are
  supported
  ([#592](https://github.com/PEtab-dev/libpetab-python/pull/592))

PEtab v1:
* In the parameter mapping, a parameter table entry for a model parameter
  with a non-numeric initial assignment (e.g., `k_base + 1`) replaces that
  initial assignment, as for numeric initial assignments and as in PEtab v2.
  Previously, the initial assignment still
  applied in the model, while condition and measurement table references to
  the parameter used the parameter table value. `NaN` in the condition table
  maps a parameter to its initial assignment, if it has one, instead of its
  SBML `value` attribute; for non-numeric initial assignments, the parameter
  remains unmapped and `get_model_for_condition` keeps the initial assignment.
  A `ValueError` is raised if such a parameter has a value for only one of
  the preequilibration and simulation conditions.
  **This changes the mapping, and thus the results, for problems with
  parameter table entries or condition table `NaN`s for parameters with
  initial assignments**
  ([#643](https://github.com/PEtab-dev/libpetab-python/pull/643),
  [#656](https://github.com/PEtab-dev/libpetab-python/pull/656))
* `create_parameter_df(..., include_optional=True)` no longer includes
  parameters with a non-closed-form initial assignment (e.g., `k_base + 1`),
  unless they are referenced as overrides in the measurement table or as
  values in the condition table, since a parameter table entry would replace
  the assignment. Targets of closed-form initial assignments (e.g., `2 * 3`)
  get the value of the assignment as nominal value instead of the SBML
  `value` attribute
  ([#643](https://github.com/PEtab-dev/libpetab-python/pull/643))
* `sbml.get_model_for_condition` no longer ignores parameter values of 0
  (nominal values and condition table values). Previously, these parameters
  kept their model values and any initial assignments or assignment rules
  ([#648](https://github.com/PEtab-dev/libpetab-python/pull/648))
* Validation: `lint_problem` reports an error for placeholder parameters that
  are model entities, condition table columns, mapping table entries or
  observable IDs, or that are used in another observable, the condition table
  or the measurement table, and for noise placeholders used in the observable
  formula (new `assert_placeholders_only_used_in_own_observable`).
  As `petab1to2` validates its input, it now rejects such problems
  ([#605](https://github.com/PEtab-dev/libpetab-python/pull/605))
* Validation of the parameter table (`check_parameter_df`, and thus
  `lint_problem`) reports the following errors, which `petab1to2` now also
  rejects:
  * Invalid `estimate` values and non-numeric `lowerBound`, `upperBound`, and
    `nominalValue` values are reported as errors naming the affected
    parameters, instead of crashing or passing silently. `estimate` must be
    the number 0 or 1, or the string `"0"` or `"1"`; booleans and other
    strings, such as `"1.0"`, are rejected. The `estimate` column is now
    interpreted consistently throughout `petab.v1`; previously, the string
    `"1"` was treated as not estimated by, e.g., `get_optimization_parameters`
    ([#650](https://github.com/PEtab-dev/libpetab-python/pull/650))
  * Missing bounds of estimated parameters are reported as such, instead of
    as `lowerBound` greater than `upperBound`, and bound checks report all
    affected parameters
    ([#650](https://github.com/PEtab-dev/libpetab-python/pull/650))
  * Non-estimated parameters with an empty `nominalValue` are reported as
    errors
    ([#640](https://github.com/PEtab-dev/libpetab-python/pull/640))

PEtab v2:
* Infinite parameter bounds are validated according to PEtab 2.0 erratum E1:
  `lowerBound=inf` and `upperBound=-inf` are rejected; if any estimated
  parameter has a prior, estimated parameters with infinite bounds require an
  explicit prior, which is now checked by `petablint`. `Problem.get_priors`
  and `Problem.get_startpoint_distributions` raise a `ValueError` naming
  estimated parameters with infinite bounds and no prior
  ([#601](https://github.com/PEtab-dev/libpetab-python/pull/601))
* `Problem.sample_parameter_startpoints` no longer fails for maximum
  likelihood problems or problems without estimated parameters, and no longer
  accepts and ignores arbitrary keyword arguments
  ([#601](https://github.com/PEtab-dev/libpetab-python/pull/601))
* Empty model IDs in the measurement table are no longer rejected as `nan`
  with pandas 3 or nullable string columns
  ([#628](https://github.com/PEtab-dev/libpetab-python/pull/628))

PEtab v2 validation:
* New validation task `CheckPlaceholdersOnlyUsedInOwnObservable`:
  placeholders must not be used in other observables, the condition table or
  measurement overrides, and noise placeholders must not be used in the
  observable formula
  ([#606](https://github.com/PEtab-dev/libpetab-python/pull/606))
* New validation task `CheckGloballyUniqueIds`: identifiers, including
  observable and noise placeholders, must be unique within the problem and
  must not be model entity IDs. It replaces
  `CheckObservablesDoNotShadowModelEntities` in the default validation tasks
  and the corresponding checks in `CheckMappingTable`
  ([#606](https://github.com/PEtab-dev/libpetab-python/pull/606))
* New validation task `CheckModelEntityEligibility`: reports model entities
  that the PEtab v2 specification does not allow as condition targets (e.g.,
  targets of assignment rules) or in the parameter table (e.g., targets of
  event assignments). Currently implemented for SBML models
  ([#623](https://github.com/PEtab-dev/libpetab-python/pull/623))
* No longer reported as missing parameters: `time` in condition target
  values and in observable or noise formulas of PySB or BNGL models, and
  mapping table aliases of model entities in condition target values. A
  parameter table entry `time` is now reported as extraneous
  ([#588](https://github.com/PEtab-dev/libpetab-python/pull/588),
  [#625](https://github.com/PEtab-dev/libpetab-python/pull/625))
* `CheckInitialChangeSymbols` no longer fails with `UnboundLocalError` or
  reports changes of another condition if an experiment starts with an
  undefined condition
  ([#626](https://github.com/PEtab-dev/libpetab-python/pull/626))

`ExperimentsToSbmlConverter`:
* `time` in condition target values is converted to the SBML time csymbol
  instead of a constant parameter with value 0
  ([#595](https://github.com/PEtab-dev/libpetab-python/pull/595))
* No event assignments are created for species that are assignment rule
  targets when a compartment is resized after the first period, which
  resulted in invalid SBML
  ([#651](https://github.com/PEtab-dev/libpetab-python/pull/651))
* Condition IDs that select PEtab SciML array data are kept in the converted
  experiments, so that experiments that differ only in their array inputs
  remain distinguishable. Periods may combine such condition IDs with
  condition-table conditions, and conditions that both select array data and
  have changes are converted instead of being skipped
  ([#658](https://github.com/PEtab-dev/libpetab-python/pull/658))

`petab1to2`:
* Different combinations of pre-equilibration and simulation conditions no
  longer get the same experiment ID (e.g., pre-equilibration `a_` with
  simulation `b`, and pre-equilibration `a` with simulation `_b`), and
  experiment IDs no longer clash with condition, observable, or parameter IDs
  ([#636](https://github.com/PEtab-dev/libpetab-python/pull/636))
* Fixed a pandas deprecation warning, which would become an error with future
  pandas versions, for an all-empty `observableTransformation` column, or an
  all-empty `noiseDistribution` column next to an `observableTransformation`
  column
  ([#635](https://github.com/PEtab-dev/libpetab-python/pull/635))

PEtab SciML extension:
* Hybridization target values are written and validated as PEtab math
  instead of sympy strings (e.g., `x^2` instead of `x**2.0`), so written
  hybridization tables can be read again
  ([#590](https://github.com/PEtab-dev/libpetab-python/pull/590))
* `CheckArrayDataFiles` requires, for each array input, that the first period
  of every experiment selects exactly one dataset (or that a global dataset
  exists), instead of requiring a dataset for every condition ID of every
  first period. Semicolon-delimited dataset names are split into condition
  IDs, and the global dataset name `0` is no longer treated as a condition
  ID. `CheckInitialChangeSymbols` no longer reports array-data condition IDs
  as undefined conditions
  ([#658](https://github.com/PEtab-dev/libpetab-python/pull/658))

**Performance**

* `petab.v2.reparametrize_log` and `petab1to2(..., reparametrize=...)` are
  faster for problems with many parameters or large condition tables, and
  for large SBML models with many PEtab IDs
  ([#627](https://github.com/PEtab-dev/libpetab-python/pull/627),
  [#655](https://github.com/PEtab-dev/libpetab-python/pull/655))
* PEtab v2: loading large condition and measurement tables is faster.
  Conditions are now kept in the order of their first occurrence in the
  condition table, instead of being sorted by ID
  ([#634](https://github.com/PEtab-dev/libpetab-python/pull/634))
* PEtab v2 validation: `CheckValidConditionTargets` is faster for problems
  with many conditions and experiments
  ([#626](https://github.com/PEtab-dev/libpetab-python/pull/626))
* `ExperimentsToSbmlConverter` no longer creates a period-start event and an
  experiment indicator for a period without changes to encode, such as the
  main period of an experiment with pre-equilibration without conditions
  ([#645](https://github.com/PEtab-dev/libpetab-python/pull/645))

**Other changes**

* Follow SPEC 0 instead of NEP 29 for minimum supported dependency versions.
  Require `numpy>=2.2`, and for the `vis` extra, `matplotlib>=3.10` and
  `scipy>=1.15`
  ([#578](https://github.com/PEtab-dev/libpetab-python/pull/578))
* `petab1to2` writes the changes of each condition as contiguous rows, in the
  order of the PEtab v1 condition table rows and columns
  ([#637](https://github.com/PEtab-dev/libpetab-python/pull/637))

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.10.0...v0.11.0

## 0.10 series

### 0.10.0

**Breaking changes**
* Removed the deprecated top-level aliases for `petab.v1` (deprecated since
  0.4.0). Accessing `petab.<name>` or importing `petab.<module>` for anything
  other than `petab.v1`, `petab.v2`, `petab.ENV_NUM_THREADS` and
  `petab.__version__` now raises `AttributeError` / `ModuleNotFoundError`.
  Use `petab.v1.<name>` instead, e.g., `import petab.v1 as petab`.
  `import petab` no longer imports `petab.v1`.
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/538)
* Require `pandas>=2.3`. `get_{condition,observable,parameter,mapping}_df`
  no longer modify DataFrames passed by the caller
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/571)
* Removed the `tests`, `doc` and `quality` extras. Development dependencies
  are now dependency groups. New `all` extra for all optional features
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/564)
* `petab.v2.Parameter` has a new `name` field for the `parameterName` column,
  which was previously stored as an extra attribute `parameterName`.
  `BaseTable` subclasses now implement `_to_df` instead of `to_df`.
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/543)

**Fixes**

`petablint`:
* `petablint` no longer fails for PEtab v2 problems with only warnings,
  consistent with PEtab v1. Warnings are still reported.
  The previous behavior can be restored via `--fail-on-warnings`
  (currently only effective for PEtab v2)
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/569)

v1:
* Raise a clear error for a PEtab YAML file with an empty `problems` section
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/521)
* `petab.v1.sbml.get_model_for_condition` no longer turns rate-rule targets
  that are overridden in the condition table into constants
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/520)

v2 tables and files:
* Loading and saving v2 tables no longer adds a spurious `index` column
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/542)
* `to_df` no longer fails for empty v2 parameter, observable and measurement
  tables
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/543)
* `petab.v2.ConditionTable.from_df` no longer stores the condition ID on
  each `Change`, which caused renamed conditions to be written with their
  old ID
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/551)
* `petab.v2.ProblemConfig.to_yaml` no longer writes empty optional entries
  (`condition_files`, `experiment_files`, `mapping_files`, `extensions`)
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/547)

v1-to-v2 conversion (`petab1to2`):
* Keep pre-equilibration for conditions that set nothing, order placeholders
  by index instead of lexicographically, rescale noise and priors when
  converting `log10` to `log`, and fix the conversion of `logNormal`,
  `logLaplace` and `parameterScaleUniform` priors
  (by @FFroehlich in
  https://github.com/PEtab-dev/libpetab-python/pull/532,
  https://github.com/PEtab-dev/libpetab-python/pull/533,
  https://github.com/PEtab-dev/libpetab-python/pull/535, and
  https://github.com/PEtab-dev/libpetab-python/pull/536)
* No longer add default `uniform` priors to non-estimated parameters, or if
  no estimated parameter has an objective prior
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/539)
* No longer write condition tables without any condition-specific changes
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/554)
* Rename a pre-existing `experimentId` column in the measurement table to
  `experimentId_v1*` instead of a random name, and warn about it
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/572)

v2 converters:
* `petab.v2.converters.ExperimentsToSbmlConverter` now creates flat initial
  assignments, which previously were nested once per experiment and failed
  for problems with many experiments
  (by @FFroehlich in https://github.com/PEtab-dev/libpetab-python/pull/546)
* `petab.v2.converters.ExperimentsToSbmlConverter` now assigns a priority to
  a pre-existing event without priority if it is the only such event, so
  that PEtab condition changes are applied before its assignments.
  Previously, their order was undefined
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/562)

Math:
* `petab_math_str` now produces valid PEtab math expressions for boolean
  operators, (in)equality, `min`/`max`, powers with negative bases, and
  `pi`/`e`, and prints floats without loss of precision. PEtab v2 condition
  and measurement tables now write expressions in PEtab syntax
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/545)

**Features**

v2 problems and tables:
* `petab.v2.Problem.split_by_model` splits a multi-model problem into
  single-model problems. `petab.v2.Problem.validate` now supports
  multi-model problems
  (by @FFroehlich in https://github.com/PEtab-dev/libpetab-python/pull/537)
* `petab.v2.Problem.get_unused_id` returns an identifier that is not yet
  used in the problem or its model
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/561)
* PEtab v2 tables can omit empty columns or columns at their default values
  via `to_df(columns=...)`, `to_tsv(columns=...)` and
  `Problem.to_files(columns=...)`, or globally via `petab.v2.set_options` and
  `petab.v2.option_context`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/543)
* Added `petab.v2.C.PROBLEM_CONFIG_REQUIRED_KEYS` and
  `petab.v2.C.PROBLEM_CONFIG_OPTIONAL_KEYS`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/547)

v1-to-v2 conversion (`petab1to2`):
* `petab1to2` and `petab_files_1to2` can skip validation via `validate=False`
  (by @FFroehlich in https://github.com/PEtab-dev/libpetab-python/pull/534)
* `petab1to2` and `petab_files_1to2` can preserve the objective function of
  log-scaled parameters with `parameterScale*` priors via
  `reparametrize="priors"` or `reparametrize="all"`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/539)

v2 converters:
* `petab.v2.reparametrize_log` estimates parameters on log scale by replacing
  them with new log-transformed parameters
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/560)
* `petab.v2.converters.assignments_to_experiments` converts time-dependent
  piecewise assignment rules in the model to experiment periods. Supported
  are step changes at fixed switching times, including sums and nested
  piecewise functions, and values that change linearly with time, which
  are implemented via a rate rule
  (by @BSnelling and @FFroehlich in
  https://github.com/PEtab-dev/libpetab-python/pull/527,
  https://github.com/PEtab-dev/libpetab-python/pull/556,
  https://github.com/PEtab-dev/libpetab-python/pull/557,
  https://github.com/PEtab-dev/libpetab-python/pull/559,
  https://github.com/PEtab-dev/libpetab-python/pull/573, and
  https://github.com/PEtab-dev/libpetab-python/pull/574)

Math:
* `petab.v1.math.petab_symbol` (also in `petab.v2.math`) creates sympy
  symbols with the same assumptions as `sympify_petab`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/563)

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.9.0...v0.10.0

## 0.9 series

### 0.9.0

This release will require Python>=3.12 and numpy>=2.1.

**Fixes**
* Fixed the mean of residuals and added an option to choose between
  normalized and unnormalized errors in `plot_goodness_of_fit`
  (by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/473)
* Made `scipy` a lazy import, so it is no longer required unless
  probability distributions are actually used
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/486)
* Fixed `PetabStrPrinter` for non-integer rational exponents
  (by @wshlavacek in https://github.com/PEtab-dev/libpetab-python/pull/489)
* Fixed spurious `nan`-related warnings in `Subplot.from_df`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/496)
* Fixed a missing `return` in the noise distribution merge of
  `petab1to2`, which caused `noiseDistribution` to always be `NaN` after
  conversion
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/502)
* Fixed the PEtab v2 extension config model
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/506)
* Fixed SBML math parsing by using `sbmlmath` instead of
  `sympy.sympify`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/509)

**Features**
* Added support for PEtab SciML problems, including a dedicated linter
  (by @BSnelling, @m-philipps and @dilpath   in https://github.com/PEtab-dev/libpetab-python/pull/482
  https://github.com/PEtab-dev/libpetab-python/pull/505,
  https://github.com/PEtab-dev/libpetab-python/pull/499,
  https://github.com/PEtab-dev/libpetab-python/pull/498,
  https://github.com/PEtab-dev/libpetab-python/pull/511,
  https://github.com/PEtab-dev/libpetab-python/pull/513, and
  https://github.com/PEtab-dev/libpetab-python/pull/516)
* Added support for BNGL models
  (by @wshlavacek in https://github.com/PEtab-dev/libpetab-python/pull/508)
* Added linting of the mapping table, and allowed pure annotation-only
  mapping entries
  (by @m-philipps and @BSnelling in
  https://github.com/PEtab-dev/libpetab-python/pull/480 and
  https://github.com/PEtab-dev/libpetab-python/pull/500)
* Minor improvements to the v1-to-v2 converter: warn when dropping
  `parameterScale`/`initializationPriorType`/`initializationPriorParameters`,
  and use the experiments table column order suggested by the PEtab format
  (by @m-philipps in https://github.com/PEtab-dev/libpetab-python/pull/479)

## 0.8 series

### 0.8.2

**Fixes**
* We now support pandas>=3.0
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/471)
* Updated to the latest PEtab v2 schema
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/470)
* Fixed some warnings
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/475)

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.8.1...v0.8.2

### 0.8.1

The only change in this release is requiring pandas<3 until we support
the new pandas 3 API.

### 0.8.0

**Fixes**
* Handle `KeyError` in CheckInitialChangeSymbols
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/459)
* Fix return type in `petab.v2.calculate`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/464)
* Implement sampling for v2 prior distributions
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/461)

**Features**
* Add `v2.Problem.__repr__`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/458)
* Add `LogUniform` distribution
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/465)
* Add `v2.Problem.has_{map,ml}_objective`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/463)

**Other**
* Require Python>=3.11 per nep-0029
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/462)
* v2: Remove `log10-normal` distribution per updated spec
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/456)
* Remove `petab.v2`-is-experimental warnings
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/457)
  It still is, but we no longer spam users with warnings.

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.7.0...v0.8.0


## 0.7 series

### 0.7.0

**Fixes**

* Misc minor `petab.v2`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/445
  and https://github.com/PEtab-dev/libpetab-python/pull/450)
* Fixed serialization of `priorParameters`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/449)

**Features**

* Added `PySBModel.to_str`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/451)
* Added `id` field to `v2.ProblemConfig`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/442)
* Updated `ExperimentsToEventsConverter` to changed initialization semantics
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/443)
* Added `v2.Problem.{get_output_parameters,get_x_nominal_dict}`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/447)
* Extended PEtab v2 mapping table validation
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/452)

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.6.0...v0.7.0

## 0.6 series

### 0.6.0

**Fixes**

* Implement proper truncation for prior distributions
  (parameter bounds now truncate the prior distribution instead of putting
  extra probability mass on the bounds)
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/335)
* Fixed `get_required_parameters_for_parameter_table`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/340)
* Fixed `Prior.from_par_dict` for missing `priorParameters` columns
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/341)
* Fixed petablint v2 warning
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/342)
* Fixed linter failing on missing `noiseFormula`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/367)
* Fixed v2 import Deprecation warning
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/346)
* petab.calculate: compare all common columns
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/347)
* Fixed version checks
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/350)
* Create output directories in `write_*_df`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/352)
* Handle `observableTransformation` in `petab.v1.simulate.sample_noise`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/383)
* Fixed residual calculation in `v1.calculate`
  (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/395)
* Allow empty string "" in columns to be overridden with default values in priors
  (by @PaulJonasJost in https://github.com/PEtab-dev/libpetab-python/pull/384)
* Fixed `goodness_of_fit` plot and add color parameter
  (by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/402
  & https://github.com/PEtab-dev/libpetab-python/pull/437,
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/440)
* Plot without vis spec without `ids_per_plot`
  (by @PaulJonasJost in https://github.com/PEtab-dev/libpetab-python/pull/386)

**Deprecations**

* Using any PEtab-v2-related functionality currently in `petab.v1` is
  deprecated and will be removed in a subsequent release.
  Use `petab.v2` instead.

  This affects, for example, PEtab-v2-specific constants `petab.v1.C`
  (use `petab.v2.C` instead), `petab.v1.mapping`,
  or anything mapping-table-related in `petab.v1.Problem`.

**Features**

* Substantially extended and updated `petab.v2` for working with PEtab v2 problems.

  PEtab v2 is still in [draft](https://petab.readthedocs.io/en/latest/v2/documentation_data_format.html) stage -- feedback is welcome!

  * PEtab v2 support for `petablint`
  * The library uses pydantic-based objects for most PEtab entities instead of
    plain DataFrames
  * Functionality for converting PEtab v1 problems to (the current state of) PEtab v2

  At least until PEtab v2 is finalized, the `petab.v2` API may change rapidly, and should not be considered stable.

* SbmlModel enhancements
  (by @fbergmann in https://github.com/PEtab-dev/libpetab-python/pull/333)
* Added `SbmlModel.from_antimony` (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/331)
* Added `SbmlModel.{to_antimony,to_sbml_str}` (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/371)
* Enable passing the base path to `Problem.from_yaml` (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/327)
* Functions for adding conditions/observables/parameter to `Problem` (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/328)
* Added `evaluate: bool` argument to math parser (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/365)
* Added petab-compatible sympy string-printer (`PetabStrPrinter`/`petab_math_str`) (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/364)
* Prettified linter output (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/401)
* Store problem configuration in `Problem` (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/326)
* Store path info in *Table objects (by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/416)

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.5.0...v0.6.0

## 0.5 series

### 0.5.0

**Fixes**
* Circumvent `SettingWithCopyWarning`

  by @m-philipps in https://github.com/PEtab-dev/libpetab-python/pull/306

* If `flatten_timepoint_specific_output_overrides` makes the visualization
  table invalid, remove it from `Problem`

  by @m-philipps in https://github.com/PEtab-dev/libpetab-python/pull/316

**Features**

* Added `petab.v2.models` by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/302
* Added `petab.v1.priors.priors_to_measurements(...)` for replacing
  `objectivePrior*` by observables/measurements

  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/309, https://github.com/PEtab-dev/libpetab-python/pull/315, https://github.com/PEtab-dev/libpetab-python/pull/317

* Make model id optional for `PySBModel`

  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/318

* Implemented `Model.__repr__`

  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/319

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.4.1...v0.5.0

## 0.4 series

This series contains many changes related to the new `petab.v2` subpackage. `petab.v2` should not be considered stable; the `petab.v2` API may change rapidly until we release libpetab-python v1.0.0.

### 0.4.1

* Fix: keep previously-optional dependencies optional by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/298
* Add petab.v2.C by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/299

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.4.0...v0.4.1

### 0.4.0

**Prepare for PEtab v2**

To enable ongoing support for PEtab v1, while "forking" the v1 code for PEtab v2, the old code base is now available at `petab.v1`, and the new code base will be at `petab.v2`. For now, old `import petab.*` statements still work, but are marked as deprecated, and `import petab.v1.*` should be used instead. `petablint` will be designed for use with only full PEtab problems in future too, rather than individual tables -- partial problems will be supported to validate individual tables.

* Add PEtab math parser and sympy converter by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/260
* Deprecate petablint with individual tables by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/274
* Introduce petab.v1 package by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/282
* Separate v1 and v2 tests by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/284
* Add petab.v2.Problem by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/285
* PEtab v1 to v2 converter by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/281
* Fix imports related to v1 subpackage by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/293

**Validation**

Validation will become increasingly atomic and OOP, to support extension-specific validation in PEtab v2.

* Validator: check for positive bounds for log-scaled parameter by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/278
* Validator: check prior parameters by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/279
* Fix validation for remote files by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/287
* New validation API by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/288

**Documentation**

* Fixed formatting / missing type annotations by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/292
* Added versioning and deprecation policy by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/277

**Other changes**

* Simplify yaml schema by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/264
* Handle numpy types in sympify_petab by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/294
* New `get_path_prefix` method to get the base path for relative paths in PEtab problem YAML by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/280

**New Contributors**

* @dependabot made their first contribution in https://github.com/PEtab-dev/libpetab-python/pull/267

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.3.0...v0.4.0

## 0.3 series

### 0.3.0

**This release requires `python>=3.10`**

**Features**
* Visualization: Make line plot lines configurable via
  `petab.visualize.plotter.measurement_line_kwargs and
  `petab.visualize.plotter.simulation_line_kwargs`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/254
* Validator: check that `datasetId`s referenced in visualization tables exists
  in measurement tables
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/255

**Fixes**
* Drop an index if it's reset
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/262

## New Contributors
* @PaulJonasJost made their first contribution in https://github.com/PEtab-dev/libpetab-python/pull/250

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.9...v0.3.0

## 0.2 series

### 0.2.9

* Fixed a bug in `SbmlModel.get_free_parameter_ids_with_values` that led to
  potentially wrong initial values in the parameter mapping for parameters that
  are targets of `initialAssignment`s (the value from their `value` was taken
  instead of the initial assignment)
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/248

### 0.2.8

* Fixed pandas `FutureWarning` in `petab/visualize/lint.py`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/242
* Added `petab.Problem.n_{estimated,measurements,priors}`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/243
* Require pyarrow
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/244

* **Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.7...v0.2.8

### 0.2.7

* Fixed a bug in `flatten_timepoint_specific_output_overrides`, which
  did not handle numeric values correctly

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.6...v0.2.7

### 0.2.6

* Fixed `flatten_timepoint_specific_output_overrides` not supporting
  observableParameter overrides as placeholders in noise formulae
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/235
* Visualization: fixed replicate sorting
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/232
* Doc: Revised visualization examples
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/236

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.5...v0.2.6

### 0.2.5

* Fix accessing `preequilibrationConditionId` without checking for presence
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/228
* Startpoint sampling for a subset of parameters
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/230
* Treat `observableParameter` overrides as placeholders in noise formulae
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/231

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.4...v0.2.5

### 0.2.4

* Made figure sizes for visualization functions customizable via `petab.visualize.plotting.DEFAULT_FIGSIZE`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/222
* Fixed Handling missing `nominalValue` in `Problem.get_x_nominal`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/223
* Fixed pandas 2.1.0 `FutureWarnings`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/226
* Added pre-commit-config, ran black, isort, ...
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/225

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.3...v0.2.4

### 0.2.3

* Fixed validation failures in case of missing optional fields in visualization tables
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/214
* Make validate_visualization_df work without matplotlib installation
  by @dweindl @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/215

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.2...v0.2.3

### 0.2.2

* Fixed IndexError with numpy 1.25.0 by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/209
* Made `SbmlModel.from_file(..., model_id)` optional by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/207

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.1...v0.2.2

### 0.2.1

Fixes:
* Fixed an issue in `Problem.to_files(model_file=...)` (#204)
* Fixed `PySBModel.get_parameter_value`, which incorrectly returned the parameter name instead of its value (#203)

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.2.0...v0.2.1

### 0.2.0

Note: petab 0.2.0 requires Python>=3.9

Features:
* Plot measurements for t = 'inf'
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/149
* Added validation for visualization files
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/184
  https://github.com/PEtab-dev/libpetab-python/pull/189
* Startpoints as dict
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/188
* Residuals plot
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/187
  https://github.com/PEtab-dev/libpetab-python/pull/191
* add goodness of fit plot
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/192
* Add PySBModel for handling of PySB models
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/145

Fixes
* Vis: Don't fail on missing simulations
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/185
* prevent strings being parsed as nan in get_visualization_df
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/193
* Fix get_model_for_condition
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/194
* Simulator: rename measurement column to simulation
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/199
* Fix sympy symbol name clashes
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/202

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.1.30...v0.2.0

## 0.1 series

### 0.1.30

Various smaller fixes:

* Vis: Handle missing data more gracefully by @dweindl
  in https://github.com/PEtab-dev/libpetab-python/pull/175
* Fix test dependencies: scipy by @dweindl
  in https://github.com/PEtab-dev/libpetab-python/pull/177
* Add `petab.Problem.__str__` by @dweindl
  in https://github.com/PEtab-dev/libpetab-python/pull/178
* Fix deprecated tight layout matplotlib by @yannikschaelte
  in https://github.com/PEtab-dev/libpetab-python/pull/180
* Move tests to tox by @yannikschaelte
  in https://github.com/PEtab-dev/libpetab-python/pull/182
* Update deprecated functions in tests by @yannikschaelte
  in https://github.com/PEtab-dev/libpetab-python/pull/181
* Use petab identifier for combine archives by @fbergmann
  in https://github.com/PEtab-dev/libpetab-python/pull/179

New Contributors
* @fbergmann made their first contribution
  in https://github.com/PEtab-dev/libpetab-python/pull/179

**Full Changelog**:
https://github.com/PEtab-dev/libpetab-python/compare/v0.1.29...v0.1.30

### 0.1.29

Features:
* Method to unflatten simulation dataframe produced by flattened PEtab problem
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/171
* Methods to simplify PEtab problems
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/172

Fixes:
* Fix relative paths for model files
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/173

**Full Changelog**
https://github.com/PEtab-dev/libpetab-python/compare/v0.1.28...v0.1.29

### 0.1.28

* Fixed validation for output parameters columns in the condition table
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/161
* Added Python support policy
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/162
* Fixed typehints and deprecation warning
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/165
* Fixed SBML validation
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/168
* Fixed deprecation warning from `get_model_for_condition`
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/169

**Full Changelog**:
https://github.com/PEtab-dev/libpetab-python/compare/v0.1.27...v0.1.28

### 0.1.27

Features:
* Added method to check if measurement time is at steady-state by @dilpath in
  https://github.com/PEtab-dev/libpetab-python/pull/124
* Create dummy simulation conditions dataframe for empty measurements by
  @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/127
* Validator: Report empty noiseFormula by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/134
* Speedup visspec assembly / fix deprecation warning by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/135
* Handle incomplete PEtab problems in `petab.Problem.from_yaml` by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/138
* Argument forwarding for
  `Problem.get_optimization_to_simulation_parameter_mapping` by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/159
* Added candidate schema for version 2
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/142
* `get_parameter_df`: Allow any collection of parameter tables by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/153,
  @m-philipps in https://github.com/PEtab-dev/libpetab-python/pull/156,
  @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/157
* Updated visualization example notebooks
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/137,
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/146,
  by @plakrisenko in https://github.com/PEtab-dev/libpetab-python/pull/147
* Added support for PEtab problems with multiple condition files
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/152
* Added abstraction for (SBML) models by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/133

Fixes:
* Apply get table method before write table method to ensure correct index
  by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/126
* petablint: Fix incorrect noise-parameter-mismatch error message
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/129
* Fixed handling of NaN values for parameters in condition table
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/150
* More informative `petab.calculate` errors
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/151

Removals:
* Removed ancient/deprecated default file naming scheme
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/132
* Removed ancient deprecated functions related to specifying observables/noise
  models inside SBML
  by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/140
  https://github.com/PEtab-dev/libpetab-python/pull/131
* Removed deprecated visualization functions
   by @dweindl in https://github.com/PEtab-dev/libpetab-python/pull/130

**New Contributors**
* @m-philipps made their first contribution in https://github.com/PEtab-dev/libpetab-python/pull/156

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.1.26...v0.1.27

### 0.1.26

* Fix SBML Rule handling logic by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/120

### 0.1.25
* Fix for pytest 7.1 by @yannikschaelte in https://github.com/PEtab-dev/libpetab-python/pull/112
* Fix jinja version by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/115
* Add steady state constant by @dilpath in https://github.com/PEtab-dev/libpetab-python/pull/114
* Omit measurement processing if not relevant for parameter mapping by @FFroehlich in https://github.com/PEtab-dev/libpetab-python/pull/117

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.1.24...v0.1.25

### 0.1.24

* Added method to generate condition-specific SBML models by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/108
* GHA: Regular package installation instead of -e by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/106
* Fixed unclosed file warnings by @dilpath in
  https://github.com/PEtab-dev/libpetab-python/pull/107

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.1.23...v0.1.24

### 0.1.23

* Added command line interface for plotting by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/98
* Fixed petab.visualize.data_overview.create_report by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/96,
  https://github.com/PEtab-dev/libpetab-python/pull/104
* Vis: Fixed cropped errorbars by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/99
* Fixed pandas deprecation warning by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/103

... and other changes by @plakrisenko, @dweindl

**Full Changelog**: https://github.com/PEtab-dev/libpetab-python/compare/v0.1.22...v0.1.23

### 0.1.22

* Allow zero bounds for log parameters by @FFroehlich in
  https://github.com/PEtab-dev/libpetab-python/pull/83
* Adapt to Matplotlib 3.5 by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/86
* Allow specifying file format for visualization by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/85
* Visualization: Don't mess with rcParams by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/90
* Linter: Check condition IDs are unique by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/92
* Add support for `pathlib` for reading PEtab tables by @dweindl, @dilpath
  in https://github.com/PEtab-dev/libpetab-python/pull/93,
  https://github.com/PEtab-dev/libpetab-python/pull/91
* Run tests also on Python 3.10 by @dweindl in
  https://github.com/PEtab-dev/libpetab-python/pull/88
* Fix remote file retrieval on Windows @dweindl, @dilpath
  in https://github.com/PEtab-dev/libpetab-python/pull/91
* Fix test suite for Windows @dweindl, @dilpath
  in https://github.com/PEtab-dev/libpetab-python/pull/91

**Full Changelog**:
https://github.com/PEtab-dev/libpetab-python/compare/v0.1.21...v0.1.22

### 0.1.21

* PEtab spec compliance: measurements must now be not null, and numeric (#76)
  * Users who relied on null measurements for simulation/plotting are
    recommended to store these dummy simulation-only measurements in an
    additional file, separate to real measurements used for calibration
* Improve Unicode support (#79, fixes #77)
* Convenience methods to scale or unscale a parameter vector (#78)

### 0.1.20

* Visualization: plot additional simulation points (not only at measurements) (#62), bugfix (#68)
* Documentation: visualization, observables, simulation, Sphinx fixes (#67)
* Lint: ensure valid parameter IDs in observable and noise parameters (#69)
* Convenience method for quick export of a PEtab problem to files (#71)

### 0.1.19

* Visualization: refactoring (#58) including various bug fixes
* Validation: Fixed detection of missing observable/noise parameter overrides
  (#64)
* Optional relative paths in generated YAML (#57)

### 0.1.18

* Fixed various documentation issues
* Parameter mapping: Added option to ignore time-point specific
  noiseParameters (#51)

### 0.1.17

* Updated package URL
* Fixed noise formula check (#49)
* Fixed override check and add noise formula check (#48)
* Fixed timepoint override check (#47)

### 0.1.16

Update python version for pypi deployment, no further changes

### 0.1.15

**NOTE:** The original PEtab format + petab package repository has been split
up (PEtab-dev/libpetab-python#41). This repository now only contains the petab
Python package. The PEtab specifications and related information are available
at https://github.com/PEtab-dev/PEtab.

* Improved `petab.flatten_timepoint_specific_output_overrides` (PEtab-dev/libpetab-python#42)
* Validator: output message in case of successful check is added (PEtab-dev/PEtab#487)
* Update how-to-cite (Closes PEtab-dev/PEtab#432) (PEtab-dev/PEtab#509)
* Broadcast and mapping of scale and unscale functions (PEtab-dev/PEtab#505)
* Update Python requirement (3.7.1) (PEtab-dev/PEtab#502)
* Fix `petab.get_required_parameters_for_parameter_table`
  (PEtab-dev/libpetab-python#43)
* Fix `petab.measurement_table_has_timepoint_specific_mappings`
  (PEtab-dev/libpetab-python#44)

### 0.1.14

* Fix sampling of priors in `parameterScale` (PEtab-dev/PEtab#492)
* Clarify documentation of `parameterScale` priors
* Improvements in `petab.simulate` (PEtab-dev/PEtab#479):
  * Fix default noise distributions
  * Add option for non-negative synthetic data

### 0.1.13

* Fix for pandas 1.2.0 -- use `get_handle` instead of `get_filepath_or_buffer`
* Fix erroneous `petab_test_suite` symlink (all PEtab-dev/PEtab#493)

### 0.1.12

* Documentation update:
  * Added SBML2Julia to list of tools supporting PEtab
  * Extended PEtab introduction
  * Tutorial for creating PEtab files
* Minor fix: Default argument for optional 'model' parameter in
  `petab.lint.check_condition_df`` (PEtab-dev/PEtab#477)

### 0.1.11

* Function for generating synthetic data (PEtab-dev/PEtab#472)
* Minor documentation updates (PEtab-dev/PEtab#470)

### 0.1.10

* Fixed deployment setup, no further changes.*

### 0.1.9

Library:

* Allow URL as filenames for YAML files and SBML models (Closes PEtab-dev/PEtab#187) (PEtab-dev/PEtab#459)
* Allow model time in observable formulas (PEtab-dev/PEtab#445)
* Make float parsing from CSV round-trip (PEtab-dev/PEtab#444)
* Validator: Error message for missing IDs, with line numbers. (PEtab-dev/PEtab#467)
* Validator: Detect duplicated observable IDs (PEtab-dev/PEtab#446)
* Some documentation and CI fixes / updates
* Visualization: Add option to save visualization specification (PEtab-dev/PEtab#457)
* Visualization: Column XValue not mandatory anymore (PEtab-dev/PEtab#429)
* Visualization: Add sorting of indices of dataframes for the correct sorting
  of x-values (PEtab-dev/PEtab#430)
* Visualization: Default value for the column x_label in vis_spec (PEtab-dev/PEtab#431)


### 0.1.8

Library:

* Use ``core.is_empty`` to check for empty values (PEtab-dev/PEtab#434)
* Move tests to python 3.8 (PEtab-dev/PEtab#435)
* Update to libcombine 0.2.6 (PEtab-dev/PEtab#437)
* Make float parsing from CSV round-trip (PEtab-dev/PEtab#444)
* Lint: Allow model time in observable formulas (PEtab-dev/PEtab#445)
* Lint: Detect duplicated observable ids (PEtab-dev/PEtab#446)
* Fix likelihood calculation with missing values (PEtab-dev/PEtab#451)

Documentation:

* Move format documentation to restructuredtext format (PEtab-dev/PEtab#452)
* Document all noise distributions and observable scales (PEtab-dev/PEtab#452)
* Fix documentation for prior distribution (PEtab-dev/PEtab#449)

Visualization:

* Make XValue column non-mandatory (PEtab-dev/PEtab#429)
* Apply correct condition sorting (PEtab-dev/PEtab#430)
* Apply correct default x label (PEtab-dev/PEtab#431)


### 0.1.7

Documentation:

* Update coverage and links of supporting tools
* Update explanatory figure


### 0.1.6

Library:

* Fix handling of empty columns for residual calculation (PEtab-dev/PEtab#392)
* Allow optional fixing of fixed parameters in parameter mapping (PEtab-dev/PEtab#399)
* Fix function to flatten out time-point specific overrides (PEtab-dev/PEtab#404)
* Add function to create a problem yaml file (PEtab-dev/PEtab#398)
* Allow merging of multiple parameter files (PEtab-dev/PEtab#407)

Documentation:

* In README, add to the overview table the coverage for the supporting tools,
  and links and usage examples (various commits)
* Show README on readthedocs documentation front page (PEtab-dev/PEtab#400)
* Correct description of observable and noise formulas (PEtab-dev/PEtab#401)
* Update documentation on optional visualization values (PEtab-dev/PEtab#405, PEtab-dev/PEtab#419)

Visualization:

* Fix sorting problem (PEtab-dev/PEtab#396)
* More generously handle optional values (PEtab-dev/PEtab#405, PEtab-dev/PEtab#419)
* Create dataset id also for simulation dataframe (PEtab-dev/PEtab#408)
* Extend test suite for visualization (PEtab-dev/PEtab#418)


### 0.1.5

Library:

* New create empty observable function (issue 386) (PEtab-dev/PEtab#387)
* Deprecate petab.sbml.globalize_parameters (PEtab-dev/PEtab#381)
* Fix computing log10 likelihood (PEtab-dev/PEtab#380)
* Documentation update and typehints for visualization  (PEtab-dev/PEtab#372)
* Ordered result of `petab.get_output_parameters`
* Fix missing argument to parameters.create_parameter_df

Documentation:
* Add overview of supported PEtab feature in toolboxes
* Add contribution guide
* Fix optional values in documentation (PEtab-dev/PEtab#378)


### 0.1.4

Library:

* Fixes / updates in functions for computing llh and chi2
* Allow and require output parameters defined in observable table to be defined in parameter table
* Fix merge_preeq_and_sim_pars_condition which incorrectly assumed lists
  instead of dicts
* Update parameter mapping to deal with species and compartments in
  condition table
* Removed `petab.migrations.sbml_observables_to_table`

  For converting older PEtab files to observable table format, use one of the
  previous releases

* Visualization:
  * Fix various issues with get_data_to_plot
  * Fixed various issues with expected presence of optional columns


### 0.1.3

File format:

* Updated documentation
* Observables table in YAML file now mandatory in schema (was implicitly
  mandatory before, as observable table was required already)

Library:
* petablint:
  * Fix: allow specifying observables file via CLI (Closes PEtab-dev/PEtab#302)
  * Fix: nominalValue is optional unless estimated!=1 anywhere (Fixes PEtab-dev/PEtab#303)
  * Fix: handle undefined observables more gracefully (Closes PEtab-dev/PEtab#300) (PEtab-dev/PEtab#351)
* Parameter mapping:
  * Fix / refactor parameter mapping (breaking change) (PEtab-dev/PEtab#344)
    (now performing parameter value and scale mapping together)
  * check optional measurement cols in mapping (PEtab-dev/PEtab#350)
* allow calculating llhs (PEtab-dev/PEtab#349), chi2 values (PEtab-dev/PEtab#348) and residuals (PEtab-dev/PEtab#345)
* Visualization
  * Basic Scatterplots & lot of bar plot fixes (PEtab-dev/PEtab#270)
  * Fix incorrect length of bool `bool_preequ` when subsetting with ind_meas
    (Closes PEtab-dev/PEtab#322)
* make libcombine optional (PEtab-dev/PEtab#338)


### 0.1.2

Library:

* Extensions and fixes for the visualization functions (PEtab-dev/PEtab#255, PEtab-dev/PEtab#262)
* Allow to extract fixed|free and scaled|non-scaled parameters (PEtab-dev/PEtab#256, PEtab-dev/PEtab#268, PEtab-dev/PEtab#273)
* Various fixes (esp. PEtab-dev/PEtab#264)
* Add function to get observable ids (PEtab-dev/PEtab#269)
* Improve documentation (esp. PEtab-dev/PEtab#289)
* Set default column for simulation results to 'simulation'
* Add support for COMBINE archives (PEtab-dev/PEtab#271)
* Fix sbml observables to table
* Improve prior and dataframe tests (PEtab-dev/PEtab#285, PEtab-dev/PEtab#286, PEtab-dev/PEtab#297)
* Add function to get parameter table with all default values (PEtab-dev/PEtab#288)
* Move tests to github actions (PEtab-dev/PEtab#281)
* Check for valid identifiers
* Fix handling of empty values in dataframes
* Allow to get numeric values in parameter mappings in scaled form (PEtab-dev/PEtab#308)

### 0.1.1

Library:

* Fix parameter mapping: include output parameters not present in SBML model
* Fix missing `petab/petab_schema.yaml` in source distribution
* Let get_placeholders return an (ordered) list of placeholders
* Deprecate `petab.problem.from_folder` and related functions
  (obsolete after introducing more flexible YAML files for grouping tables
  and models)

### 0.1.0

Data format:

* Introduce observables table instead of SBML assignment rules for defining
  observation model (PEtab-dev/PEtab#244) (moves observableTransformation and noiseModel
  from the measurement table to the observables table)
* Allow initial concentrations / sizes in condition table (PEtab-dev/PEtab#238)
* Fixes and clarifications in the format documentation
* Changes in prior columns of the parameter table (PEtab-dev/PEtab#222)
* Introduced separate version number of file format, this release being
  version 1

Library:

* Adaptations to new file formats
* Various bugfixes and clean-up, especially in visualization and validator
* Parameter mapping changed to include all model parameters and not only
  those differing from the ones defined inside the SBML model
* Introduced constants for all field names and string options, replacing
  most string literals in the code (PEtab-dev/PEtab#228)
* Added unit tests and additional format validation steps
* Optional parallelization of parameter mapping (PEtab-dev/PEtab#205)
* Extended documentation (in-source and example Jupyter notebooks)

### 0.0.2

Bugfix release

* Fix `petablint` error
* Fix minor issues in `petab.visualize`

### 0.0.1

Data format:
* Update format and documentation with respect to data and parameter scales
  (PEtab-dev/PEtab#169)
* Define YAML schema for grouping PEtab files, also allowing for more complex
  combinations of files (PEtab-dev/PEtab#183)

Library:
* Refactor library. Reorganize `petab.core` functions.
* Fix visualization w/o condition names PEtab-dev/PEtab#142
* Extend validator
* Removed deprecated functions petab.Problem.get_constant_parameters
  and petab.sbml.constant_species_to_parameters
* Minor fixes and extensions

## 0.0 series

### 0.0.0a17

Data format: *No changes*

Library:
* Extended visualization support
* Add helper function and test case to deal with timepoint-specific parameters
  flatten_timepoint_specific_output_overrides (PEtab-dev/PEtab#128) (Closes PEtab-dev/PEtab#125)
* Fix get_noise_distributions: so far we got 'normal' everywhere due to
  wrong grouping (PEtab-dev/PEtab#147)
* Fix create_parameter_df: Exclude rule targets (PEtab-dev/PEtab#149)
* Verify condition table column names occur as model parameters
  (Closes PEtab-dev/PEtab#150) (PEtab-dev/PEtab#151)
* More informative error messages in case of wrongly set observable and
  noise parameters (Closes PEtab-dev/PEtab#118) (PEtab-dev/PEtab#155)
* Update doc for copasi import and github installation (PEtab-dev/PEtab#158)
* Extend validator to check if all required parameters are present in
  parameter table (Closes PEtab-dev/PEtab#43) (PEtab-dev/PEtab#159)
* Setup documentation for RTD (PEtab-dev/PEtab#161)
* Handle None in petab.core.split_parameter_replacement_list (Closes PEtab-dev/PEtab#121)
* Fix(lint) correct handling of optional columns. Check before access.
* Remove obsolete generate_experiment_id.py (Closes PEtab-dev/PEtab#111) PEtab-dev/PEtab#166

### 0.0.0a16 and earlier

See git history
