"""Validation of PEtab problems"""

from __future__ import annotations

import functools
import logging
import typing
import warnings
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import chain
from pathlib import Path

import pandas as pd
import sympy as sp

from .._models._entities import EntityCategory, EntityDynamics, EntityInfo
from ..v2.C import *
from .core import PriorDistribution, Problem

logger = logging.getLogger(__name__)

__all__ = [
    "CheckAllParametersPresentInParameterTable",
    "CheckArrayDataFiles",
    "CheckExperimentConditionsExist",
    "CheckExperimentTable",
    "CheckGloballyUniqueIds",
    "CheckHybridizationTable",
    "CheckInitialChangeSymbols",
    "CheckMappingTable",
    "CheckMeasuredExperimentsDefined",
    "CheckMeasuredObservablesDefined",
    "CheckMeasurementModelId",
    "CheckModel",
    "CheckModelEntityEligibility",
    "CheckNeuralNetworkModel",
    "CheckObservablesDoNotShadowModelEntities",
    "CheckOverridesMatchPlaceholders",
    "CheckPlaceholdersOnlyUsedInOwnObservable",
    "CheckPosLogMeasurements",
    "CheckPriorDistribution",
    "CheckProblemConfig",
    "CheckSciMLConditionTable",
    "CheckSciMLParameterTable",
    "CheckUndefinedExperiments",
    "CheckUniquePrimaryKeys",
    "CheckUnusedConditions",
    "CheckUnusedExperiments",
    "CheckUnusedPlaceholders",
    "CheckValidConditionTargets",
    "CheckValidParameterInConditionOrParameterTable",
    "ValidationError",
    "ValidationIssue",
    "ValidationIssueSeverity",
    "ValidationResultList",
    "ValidationTask",
    "default_validation_tasks",
    "lint_problem",
]


class ValidationIssueSeverity(IntEnum):
    """The severity of a validation issue."""

    # INFO: Informational message, no action required
    INFO = 10
    # WARNING: Warning message, potential issues
    WARNING = 20
    # ERROR: Error message, action required
    ERROR = 30
    # CRITICAL: Critical error message, stops further validation
    CRITICAL = 40


@dataclass
class ValidationIssue:
    """The result of a validation task.

    Attributes:
        level: The level of the validation event.
        message: The message of the validation event.
    """

    level: ValidationIssueSeverity
    message: str
    task: str | None = None

    def __post_init__(self):
        if not isinstance(self.level, ValidationIssueSeverity):
            raise TypeError(
                "`level` must be an instance of ValidationIssueSeverity."
            )

    def __str__(self):
        return f"{self.level.name}: {self.message}"

    @staticmethod
    def _get_task_name() -> str | None:
        """Get the name of the ValidationTask that raised this error.

        Expected to be called from below a `ValidationTask.run`.
        """
        import inspect

        # walk up the stack until we find the ValidationTask.run method
        for frame_info in inspect.stack():
            frame = frame_info.frame
            if "self" in frame.f_locals:
                task = frame.f_locals["self"]
                if isinstance(task, ValidationTask):
                    return task.__class__.__name__
        return None


@dataclass
class ValidationError(ValidationIssue):
    """A validation result with level ERROR."""

    level: ValidationIssueSeverity = field(
        default=ValidationIssueSeverity.ERROR, init=False
    )

    def __post_init__(self):
        if self.task is None:
            self.task = self._get_task_name()


@dataclass
class ValidationWarning(ValidationIssue):
    """A validation result with level WARNING."""

    level: ValidationIssueSeverity = field(
        default=ValidationIssueSeverity.WARNING, init=False
    )

    def __post_init__(self):
        if self.task is None:
            self.task = self._get_task_name()


class ValidationResultList(list[ValidationIssue]):
    """A list of validation results.

    Contains all issues found during the validation of a PEtab problem.
    """

    def log(
        self,
        *,
        logger: logging.Logger = logger,
        min_level: ValidationIssueSeverity = ValidationIssueSeverity.INFO,
        max_level: ValidationIssueSeverity = ValidationIssueSeverity.CRITICAL,
    ):
        """Log the validation results.

        :param logger: The logger to use for logging.
            Defaults to the module logger.
        :param min_level: The minimum severity level to log.
        :param max_level: The maximum severity level to log.
        """
        for result in self:
            if result.level < min_level or result.level > max_level:
                continue
            msg = f"{result.level.name}: {result.message} [{result.task}]"
            if result.level == ValidationIssueSeverity.INFO:
                logger.info(msg)
            elif result.level == ValidationIssueSeverity.WARNING:
                logger.warning(msg)
            elif result.level >= ValidationIssueSeverity.ERROR:
                logger.error(msg)

        if not self:
            logger.info("PEtab format check completed successfully.")

    def has_errors(self) -> bool:
        """Check if there are any errors in the validation results."""
        return any(
            result.level >= ValidationIssueSeverity.ERROR for result in self
        )


def lint_problem(problem: Problem | str | Path) -> ValidationResultList:
    """Validate a PEtab problem.

    Arguments:
        problem:
            PEtab problem to check. Instance of :class:`Problem` or path
            to a PEtab problem YAML file.
    Returns:
        A list of validation results. Empty if no issues were found.
    """

    problem = Problem.get_problem(problem)

    return problem.validate()


class ValidationTask(ABC):
    """A task to validate a PEtab problem."""

    @abstractmethod
    def run(self, problem: Problem) -> ValidationIssue | None:
        """Run the validation task.

        Arguments:
            problem: PEtab problem to check.
        Returns:
            Validation results or ``None``
        """
        ...

    def __call__(self, *args, **kwargs):
        return self.run(*args, **kwargs)


class CheckProblemConfig(ValidationTask):
    """A task to validate the configuration of a PEtab problem.

    This corresponds to checking the problem YAML file semantics.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        if (config := problem.config) is None or config.base_path is None:
            # This is allowed, so we can validate in-memory problems
            #  that don't have the list of files populated
            return None
            # TODO: decide when this should be emitted
            # return ValidationWarning("Problem configuration is missing.")

        # TODO: we need some option for validating partial vs full problems
        # check for unset but required files
        missing_files = []
        if not config.parameter_files:
            missing_files.append("parameters")

        if not config.measurement_files:
            missing_files.append("measurements")

        if not config.observable_files:
            missing_files.append("observables")

        if missing_files:
            return ValidationError(
                f"Missing files: {', '.join(missing_files)}"
            )

        return None


class CheckModel(ValidationTask):
    """A task to validate the model of a PEtab problem."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        if problem.model is None:
            return ValidationError("Model is missing.")

        if not problem.model.is_valid():
            # TODO get actual model validation messages
            return ValidationError("Model is invalid.")

        return None


class CheckMeasuredObservablesDefined(ValidationTask):
    """A task to check that all observables referenced by the measurements
    are defined."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        used_observables = {m.observable_id for m in problem.measurements}
        defined_observables = {o.id for o in problem.observables}
        if undefined_observables := (used_observables - defined_observables):
            return ValidationError(
                f"Observable(s) {undefined_observables} are used in the "
                "measurement table but are not defined in the observable "
                "table."
            )

        return None


class CheckOverridesMatchPlaceholders(ValidationTask):
    """A task to check that the number of observable/noise parameters
    in the measurements matches the number of placeholders in the observables.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        observable_parameters_count = {
            o.id: len(o.observable_placeholders) for o in problem.observables
        }
        noise_parameters_count = {
            o.id: len(o.noise_placeholders) for o in problem.observables
        }
        messages = []
        observables = {o.id: o for o in problem.observables}
        for m in problem.measurements:
            # check observable parameters
            try:
                expected = observable_parameters_count[m.observable_id]
            except KeyError:
                messages.append(
                    f"Observable {m.observable_id} is used in the measurement "
                    f"table but is not defined in the observable table."
                )
                continue

            actual = len(m.observable_parameters)

            if actual != expected:
                formula = observables[m.observable_id].formula
                messages.append(
                    f"Mismatch of observable parameter overrides for "
                    f"{m.observable_id} ({formula})"
                    f"in:\n{m}\n"
                    f"Expected {expected} but got {actual}"
                )

            # check noise parameters
            expected = noise_parameters_count[m.observable_id]
            actual = len(m.noise_parameters)
            if actual != expected:
                # no overrides defined, but a numerical sigma can be provided
                # anyway
                if len(m.noise_parameters) != 1 or (
                    len(m.noise_parameters) == 1
                    and m.noise_parameters[0].is_number
                ):
                    messages.append(
                        "No placeholders have been specified in the "
                        f"noise model for observable {m.observable_id}, "
                        "but a parameter ID "
                        "or multiple overrides were specified in the "
                        "noiseParameters column."
                    )
                else:
                    formula = observables[m.observable_id].noise_formula
                    messages.append(
                        f"Mismatch of noise parameter overrides for "
                        f"{m.observable_id} ({formula})"
                        f"in:\n{m}\n"
                        f"Expected {expected} but got {actual}"
                    )

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckPosLogMeasurements(ValidationTask):
    """Check that measurements for observables with
    log-transformation are positive."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        from .core import NoiseDistribution as ND

        log_observables = {
            o.id
            for o in problem.observables
            if o.noise_distribution in [ND.LOG_NORMAL, ND.LOG_LAPLACE]
        }
        if log_observables:
            for m in problem.measurements:
                if m.measurement <= 0 and m.observable_id in log_observables:
                    return ValidationError(
                        "Measurements with observable "
                        f"log transformation must be "
                        f"positive, but {m.measurement} <= 0 for {m}"
                    )

        return None


class CheckMeasuredExperimentsDefined(ValidationTask):
    """A task to check that all experiments referenced by measurements
    are defined."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        # TODO: introduce some option for validation of partial vs full
        #  problem. if this is supposed to be a complete problem, a missing
        #  condition table should be an error if the measurement table refers
        #  to conditions, otherwise it should maximally be a warning
        used_experiments = {
            m.experiment_id
            for m in problem.measurements
            if m.experiment_id is not None
        }

        # check that measured experiments exist
        available_experiments = {e.id for e in problem.experiments}
        if missing_experiments := (used_experiments - available_experiments):
            return ValidationError(
                "Measurement table references experiments that "
                "are not specified in the experiments table: "
                + str(missing_experiments)
            )

        return None


class CheckValidConditionTargets(ValidationTask):
    """Check that all condition table targets are valid."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        allowed_targets = (
            set(problem.model.get_valid_ids_for_condition_table())
            if problem.model
            else set()
        )
        allowed_targets |= set(problem.get_output_parameters())
        allowed_targets |= problem._get_aliases().keys()

        # condition ID -> targets
        condition_targets = {}
        for cond in problem.conditions:
            condition_targets.setdefault(cond.id, set()).update(
                change.target_id for change in cond.changes
            )
        used_targets = set().union(*condition_targets.values())

        if invalid := (used_targets - allowed_targets):
            return ValidationError(
                f"Condition table contains invalid targets: {invalid}"
            )

        # Check that changes of simultaneously applied conditions don't
        #  intersect
        for experiment in problem.experiments:
            for period in experiment.periods:
                if not period.condition_ids:
                    continue
                period_targets = set()
                for condition_id in period.condition_ids:
                    targets = condition_targets.get(condition_id, set())
                    if invalid := (period_targets & targets):
                        return ValidationError(
                            "Simultaneously applied conditions for experiment "
                            f"{experiment.id} have overlapping targets "
                            f"{invalid} at time {period.time}."
                        )
                    period_targets |= targets
        return None


class CheckUniquePrimaryKeys(ValidationTask):
    """Check that all primary keys are unique."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        # check for uniqueness of all primary keys
        counter = Counter(c.id for c in problem.conditions)
        duplicates = sorted(id_ for id_, count in counter.items() if count > 1)

        if duplicates:
            return ValidationError(
                f"Condition table contains duplicate IDs: {duplicates}"
            )

        counter = Counter(o.id for o in problem.observables)
        duplicates = sorted(id_ for id_, count in counter.items() if count > 1)

        if duplicates:
            return ValidationError(
                f"Observable table contains duplicate IDs: {duplicates}"
            )

        counter = Counter(e.id for e in problem.experiments)
        duplicates = sorted(id_ for id_, count in counter.items() if count > 1)

        if duplicates:
            return ValidationError(
                f"Experiment table contains duplicate IDs: {duplicates}"
            )

        counter = Counter(p.id for p in problem.parameters)
        duplicates = sorted(id_ for id_, count in counter.items() if count > 1)

        if duplicates:
            return ValidationError(
                f"Parameter table contains duplicate IDs: {duplicates}"
            )

        return None


class CheckGloballyUniqueIds(ValidationTask):
    """Check that identifiers are unique within the PEtab problem.

    Condition, experiment, observable, model and placeholder IDs,
    mapping table ``petabEntityId`` values and parameter IDs must not be
    defined more than once, and must not be model entity IDs.
    A parameter table entry for a model entity or a mapped entity refers
    to that entity.
    A mapping table row with an empty ``modelEntityId`` is for an entity
    that is not in any model, so its ``petabEntityId`` must not be a model
    entity ID.
    Duplicates within a single table are reported by
    :class:`CheckUniquePrimaryKeys`.

    With multiple models, IDs from the condition, experiment, observable
    and parameter tables only clash with the entities of the models they
    are used with, and IDs not used with any model don't clash with model
    entities.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        definitions = self._get_definitions(problem)
        self._add_model_entities(problem, definitions)

        if clashes := [
            f"`{id_}` ({', '.join(sources)})"
            for id_, sources in definitions.items()
            if len(sources) > 1
        ]:
            return ValidationError(
                "Identifiers must be unique within the PEtab problem: "
                + "; ".join(clashes)
            )

        return None

    @staticmethod
    def _get_definitions(problem: Problem) -> dict[str, list[str]]:
        """Get the places where IDs are defined in the PEtab tables."""
        definitions: dict[str, list[str]] = defaultdict(list)

        def add(ids: typing.Iterable[str], source: str) -> None:
            for id_ in dict.fromkeys(ids):
                definitions[id_].append(source)

        add((c.id for c in problem.conditions), "condition ID")
        add((e.id for e in problem.experiments), "experiment ID")
        add((o.id for o in problem.observables), "observable ID")
        add(
            (m.model_id for m in problem.models if m.model_id),
            "model ID",
        )
        for o in problem.observables:
            # not deduplicated: a placeholder must occur only once
            for placeholder in o.observable_placeholders:
                definitions[str(placeholder)].append(
                    f"observable placeholder of `{o.id}`"
                )
            for placeholder in o.noise_placeholders:
                definitions[str(placeholder)].append(
                    f"noise placeholder of `{o.id}`"
                )
        # identity mappings and rows without modelEntityId don't define IDs
        add(
            (
                m.petab_id
                for m in problem.mappings
                if m.model_id and m.petab_id != m.model_id
            ),
            "mapping table petabEntityId",
        )
        mapped_ids = {m.petab_id for m in problem.mappings if m.model_id}
        add(
            (p.id for p in problem.parameters if p.id not in mapped_ids),
            "parameter ID",
        )
        return definitions

    @classmethod
    def _add_model_entities(
        cls, problem: Problem, definitions: dict[str, list[str]]
    ) -> None:
        """Add the model entities that IDs clash with to `definitions`."""
        # mapping table entries for entities that are not in any model
        unmodeled_ids = {
            m.petab_id for m in problem.mappings if not m.model_id
        }
        unmodeled_source = "mapping table entry without modelEntityId"
        if len(problem.models) > 1:
            try:
                parts = problem.split_by_model()
            except ValueError:
                # reported by CheckMeasurementModelId
                return
            # mapping table and model IDs are shared by all models
            shared_ids = unmodeled_ids | {
                id_
                for id_, sources in definitions.items()
                if "model ID" in sources
                or "mapping table petabEntityId" in sources
            }
            # IDs not used with any model, e.g., of unused conditions,
            #  are not compared with any model
            ids_by_model = {
                model: set(cls._get_definitions(part)) | shared_ids
                for part in parts.values()
                for model in part.models
            }
        else:
            ids_by_model = {
                model: set(definitions) | unmodeled_ids
                for model in problem.models
            }

        for model in problem.models:
            source = (
                "model entity"
                if len(problem.models) == 1
                else f"entity of model `{model.model_id}`"
            )
            if not (ids := ids_by_model.get(model)):
                continue
            is_model_entity = model._get_model_entity_checker()
            for id_ in sorted(ids):
                unmodeled = id_ in unmodeled_ids
                # a parameter table entry for a model entity is no clash
                if definitions.get(id_) == ["parameter ID"] and not unmodeled:
                    continue
                if not is_model_entity(id_):
                    continue
                if unmodeled and unmodeled_source not in definitions[id_]:
                    definitions[id_].append(unmodeled_source)
                definitions[id_].append(source)


class CheckPlaceholdersOnlyUsedInOwnObservable(ValidationTask):
    """Check that placeholders are only used in their own observable.

    Placeholders are overridden per measurement. They must not be used in
    other observables, in the condition table, or in measurement overrides,
    and noise placeholders must not be used in the observable formula.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        # placeholder -> IDs of the observables that declare it
        declared_by: dict[str, set[str]] = defaultdict(set)
        for o in problem.observables:
            for placeholder in chain(
                o.observable_placeholders, o.noise_placeholders
            ):
                declared_by[str(placeholder)].add(o.id)

        uses = self._get_uses(problem)
        clashes = []
        for placeholder, observable_ids in declared_by.items():
            # duplicate declarations are reported by CheckGloballyUniqueIds
            where = [
                use
                for use, observable_id in uses.get(placeholder, [])
                if observable_id not in observable_ids
            ]
            if where:
                observables = ", ".join(
                    f"`{x}`" for x in sorted(observable_ids)
                )
                clashes.append(
                    f"`{placeholder}` of observable {observables} "
                    f"(used in {', '.join(where)})"
                )

        if clashes:
            return ValidationError(
                "Placeholders must only be used in their own observable: "
                + "; ".join(clashes)
            )

        return None

    @staticmethod
    def _get_uses(
        problem: Problem,
    ) -> dict[str, list[tuple[str, str | None]]]:
        """Get where symbols are used.

        :returns: Symbol ID -> list of (description, observable ID or
            ``None``).
        """
        uses: dict[str, list[tuple[str, str | None]]] = defaultdict(list)

        def add(
            expressions: typing.Iterable[sp.Basic],
            use: str,
            observable_id: str | None = None,
        ) -> None:
            for symbol in dict.fromkeys(
                str(s) for e in expressions for s in e.free_symbols
            ):
                uses[symbol].append((use, observable_id))

        for o in problem.observables:
            add([o.formula, o.noise_formula], f"observable `{o.id}`", o.id)
            noise_only = set(map(str, o.noise_placeholders)) - set(
                map(str, o.observable_placeholders)
            )
            for symbol in map(str, o.formula.free_symbols):
                if symbol in noise_only:
                    uses[symbol].append(
                        (f"observable formula of `{o.id}`", None)
                    )
        for c in problem.conditions:
            for change in c.changes:
                uses[change.target_id].append((f"condition `{c.id}`", None))
            add(
                (change.target_value for change in c.changes),
                f"condition `{c.id}`",
            )
        add(
            (
                override
                for m in problem.measurements
                for override in chain(
                    m.observable_parameters, m.noise_parameters
                )
            ),
            "measurement table",
        )
        for symbol, symbol_uses in uses.items():
            uses[symbol] = list(dict.fromkeys(symbol_uses))
        return uses


class CheckObservablesDoNotShadowModelEntities(ValidationTask):
    """A task to check that observable IDs do not shadow model entities.

    .. deprecated:: 0.11.0
       Use :class:`CheckGloballyUniqueIds`.
    """

    def __init__(self):
        warnings.warn(
            "`CheckObservablesDoNotShadowModelEntities` is deprecated, "
            "use `CheckGloballyUniqueIds` instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    def run(self, problem: Problem) -> ValidationIssue | None:
        if not problem.observables or problem.model is None:
            return None

        shadowed_entities = [
            o.id
            for o in problem.observables
            if problem.model.has_entity_with_id(o.id)
        ]
        if shadowed_entities:
            return ValidationError(
                f"Observable IDs {shadowed_entities} shadow model entities."
            )

        return None


class CheckExperimentTable(ValidationTask):
    """A task to validate the experiment table of a PEtab problem."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        messages = []
        for experiment in problem.experiments:
            # Check that there are no duplicate timepoints
            counter = Counter(period.time for period in experiment.periods)
            duplicates = sorted(
                time for time, count in counter.items() if count > 1
            )
            if duplicates:
                messages.append(
                    f"Experiment {experiment.id} contains duplicate "
                    f"timepoints: {duplicates}"
                )

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckExperimentConditionsExist(ValidationTask):
    """A task to validate that all conditions in the experiment table exist
    in the condition table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        messages = []
        available_conditions = {c.id for c in problem.conditions}
        if problem.extensions.sciml:
            # Conditions may also be defined by naming array data
            #  (PEtab SciML extension)
            available_conditions |= (
                problem.extensions.sciml._get_array_data_condition_ids()
            )
        for experiment in problem.experiments:
            missing_conditions = (
                set(
                    chain.from_iterable(
                        period.condition_ids for period in experiment.periods
                    )
                )
                - available_conditions
            )
            if missing_conditions:
                messages.append(
                    f"Experiment {experiment.id} requires conditions that are "
                    f"not present in the condition table: {missing_conditions}"
                )

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckAllParametersPresentInParameterTable(ValidationTask):
    """Ensure all required parameters are contained in the parameter table
    with no additional ones.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        if problem.model is None:
            return None

        required = get_required_parameters_for_parameter_table(problem)
        allowed = get_valid_parameters_for_parameter_table(problem)

        actual = {p.id for p in problem.parameters}
        missing = required - actual
        extraneous = actual - allowed

        # missing parameters might be present under a different name based on
        # the mapping table
        if missing:
            model_to_petab_mapping = {}
            for m in problem.mappings:
                if m.model_id in model_to_petab_mapping:
                    model_to_petab_mapping[m.model_id].append(m.petab_id)
                else:
                    model_to_petab_mapping[m.model_id] = [m.petab_id]
            missing = {
                missing_id
                for missing_id in missing
                if missing_id not in model_to_petab_mapping
                or all(
                    mapping_parameter not in actual
                    for mapping_parameter in model_to_petab_mapping[missing_id]
                )
            }

        if missing:
            override_values = _get_override_values(problem)
            messages = _override_value_errors(
                problem,
                {
                    id_: columns
                    for id_, columns in override_values.items()
                    if id_ in missing
                },
            )
            if other := missing - override_values.keys():
                messages.append(
                    "Missing parameter(s) in the model or the "
                    "parameters table: " + str(other)
                )
            return ValidationError("\n".join(messages))

        if extraneous:
            return ValidationError(
                "Extraneous parameter(s) in parameter table: "
                + str(extraneous)
            )

        return None


def _override_value_errors(
    problem: Problem, override_values: dict[str, set[str]]
) -> list[str]:
    """Get the errors for measurement-table override values that are not in
    the parameter table.

    :param override_values: The override values, mapped to the
        measurement-table columns they occur in.
    """
    other_ids = {
        **dict.fromkeys(get_placeholders(problem), "a placeholder"),
        **{e.id: "an experiment ID" for e in problem.experiments},
        **{c.id: "a condition ID" for c in problem.conditions},
        **{o.id: "an observable ID" for o in problem.observables},
        **{
            change.target_id: "a condition target and cannot be listed in "
            "the parameter table"
            for cond in problem.conditions
            for change in cond.changes
        },
    }
    resolve_model_id = _get_model_id_resolver(problem)
    model_parameter_ids = set(
        problem.model.get_valid_parameters_for_parameter_table()
    )

    model_ids = {
        id_: model_id
        for id_ in override_values
        if (
            model_id := id_
            if id_ in model_parameter_ids
            else resolve_model_id(id_)
        )
        is not None
    }
    try:
        entities = {
            e.id: e for e in problem.model._iter_entities(model_ids.values())
        }
    except NotImplementedError:
        entities = {}

    errors = []
    for id_, columns in sorted(override_values.items()):
        where = " and ".join(f"`{c}`" for c in sorted(columns))
        prefix = (
            f"`{id_}` is used in {where}, whose values must be numbers or "
            "parameter table IDs"
        )
        if id_ in other_ids:
            errors.append(f"{prefix}, but it is {other_ids[id_]}.")
            continue
        if (model_id := model_ids.get(id_)) is not None:
            if (info := entities.get(model_id)) is not None and (
                error := _parameter_table_entry_error(info, id_)
            ):
                errors.append(f"{prefix}. {error}")
                continue
            if model_id not in model_parameter_ids:
                errors.append(
                    f"{prefix}, but it is a model entity that cannot be "
                    "listed in the parameter table."
                )
                continue
        errors.append(f"{prefix}, but it is missing from the parameter table.")
    return errors


def _describe_entity(info: EntityInfo, petab_id: str | None = None) -> str:
    """Short description of an entity for messages.

    :param info: The entity.
    :param petab_id: The PEtab ID, if it is an alias of the entity.
    """
    details = [info.native_type] if info.native_type else []
    if petab_id is not None and petab_id != info.id:
        details.insert(0, f"alias of `{info.id}`")
        id_ = petab_id
    else:
        id_ = info.id
    return f"`{id_}` ({', '.join(details)})" if details else f"`{id_}`"


def _condition_target_error(
    info: EntityInfo, petab_id: str | None = None
) -> str | None:
    """Get the error that makes the entity invalid as a condition target.

    Only parameters, species, and compartments are valid, and only if
    they are of constant or differential type.

    :param info: The entity.
    :param petab_id: The PEtab ID, if it is an alias of the entity.
    :returns: The error message, or ``None`` if the entity is a valid
        condition target.
    """
    what = _describe_entity(info, petab_id)
    if info.category not in (
        EntityCategory.PARAMETER,
        EntityCategory.SPECIES,
        EntityCategory.COMPARTMENT,
    ):
        return (
            f"{what} cannot be a condition target: it is not a model "
            "parameter, species, or compartment."
        )
    if info.dynamics == EntityDynamics.ALGEBRAIC:
        return (
            f"{what} cannot be a condition target: the model defines its "
            "value algebraically."
        )
    return None


def _parameter_table_entry_error(
    info: EntityInfo, petab_id: str | None = None
) -> str | None:
    """Get the error that makes the entity invalid as a parameter-table
    entry.

    Only truly constant model parameters are valid, i.e., model parameters
    of constant type that are not the target of an event assignment.

    :param info: The entity.
    :param petab_id: The PEtab ID, if it is an alias of the entity.
    :returns: The error message, or ``None`` if the entity is a valid
        parameter-table entry.
    """
    what = (
        f"{_describe_entity(info, petab_id)} cannot be listed in the "
        "parameter table"
    )
    if info.category != EntityCategory.PARAMETER:
        return f"{what}: it is not a model parameter."
    if info.dynamics == EntityDynamics.ALGEBRAIC:
        return f"{what}: the model defines its value algebraically."
    if info.dynamics == EntityDynamics.DIFFERENTIAL:
        return f"{what}: the model defines its value by a time derivative."
    if info.event_assigned:
        return f"{what}: it is the target of an event assignment."
    return None


class CheckModelEntityEligibility(ValidationTask):
    """Check that model entities are only changed by conditions and listed
    in the parameter table where the PEtab specification allows it.

    For example, targets of assignment rules must not be condition targets,
    and targets of event assignments must not be in the parameter table.
    Most IDs that :class:`CheckValidConditionTargets` or
    :class:`CheckValidParameterInConditionOrParameterTable` already reject,
    and IDs that are not model entities, are not checked here.
    Mapping-table aliases are resolved.
    Models that do not support entity classification are skipped.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        targets = {
            change.target_id
            for cond in problem.conditions
            for change in cond.changes
        }
        parameters = {p.id for p in problem.parameters}
        aliases = problem._get_aliases()

        # To avoid duplicate errors, only check IDs that other tasks
        #  don't reject. This filter can go once those tasks are based on
        #  the entity classification.
        #  * `CheckValidConditionTargets` accepts all aliases, so all
        #    aliased condition targets are checked here.
        #  * `CheckAllParametersPresentInParameterTable` accepts the aliases
        #    in `get_valid_parameters_for_parameter_table`. Both only
        #    support single-model problems, so otherwise, all aliased
        #    parameter-table entries are checked here.
        aliased_parameters = parameters & aliases.keys()
        if len(problem.models) == 1 and aliased_parameters:
            aliased_parameters &= get_valid_parameters_for_parameter_table(
                problem
            )

        errors = []
        for model in problem.models:
            valid_targets = set(model.get_valid_ids_for_condition_table())
            valid_parameters = set(
                model.get_valid_parameters_for_parameter_table()
            )
            # PEtab ID -> model entity ID
            model_targets = {
                id_: aliases[id_] for id_ in targets & aliases.keys()
            }
            model_targets |= {id_: id_ for id_ in targets & valid_targets}
            model_parameters = {
                id_: aliases[id_] for id_ in aliased_parameters
            }
            model_parameters |= {
                id_: id_ for id_ in parameters & valid_parameters
            }
            try:
                entities = {
                    e.id: e
                    for e in model._iter_entities(
                        {*model_targets.values(), *model_parameters.values()}
                    )
                }
            except NotImplementedError:
                continue

            for ids, get_error in (
                (model_targets, _condition_target_error),
                (model_parameters, _parameter_table_entry_error),
            ):
                for id_, model_id in sorted(ids.items()):
                    if (info := entities.get(model_id)) is not None and (
                        error := get_error(info, id_)
                    ):
                        errors.append(error)

        if errors:
            return ValidationError("\n".join(errors))
        return None


class CheckValidParameterInConditionOrParameterTable(ValidationTask):
    """A task to check that all required and only allowed model parameters are
    present in the condition or parameter table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        if problem.model is None:
            return None

        allowed_in_condition_cols = set(
            problem.model.get_valid_ids_for_condition_table()
        )
        allowed_in_condition_cols |= {
            m.petab_id
            for m in problem.mappings
            if not pd.isna(m.model_id)
            and (
                # mapping table entities mapping to already allowed parameters
                m.model_id in allowed_in_condition_cols
                # mapping table entities mapping to species
                or problem.model.is_state_variable(m.model_id)
            )
        }

        allowed_in_parameter_table = get_valid_parameters_for_parameter_table(
            problem
        )

        entities_in_condition_table = {
            change.target_id
            for cond in problem.conditions
            for change in cond.changes
        }
        entities_in_parameter_table = {p.id for p in problem.parameters}

        disallowed_in_condition = {
            x
            for x in (entities_in_condition_table - allowed_in_condition_cols)
            # we only check model entities here, not output parameters
            if problem.model.has_entity_with_id(x)
        }
        if disallowed_in_condition:
            is_or_are = "is" if len(disallowed_in_condition) == 1 else "are"
            return ValidationError(
                f"{disallowed_in_condition} {is_or_are} not "
                "allowed to occur in condition table "
                "columns."
            )

        disallowed_in_parameters = {
            x
            for x in (entities_in_parameter_table - allowed_in_parameter_table)
            # we only check model entities here, not output parameters
            if problem.model.has_entity_with_id(x)
        }

        if disallowed_in_parameters:
            is_or_are = "is" if len(disallowed_in_parameters) == 1 else "are"
            return ValidationError(
                f"{disallowed_in_parameters} {is_or_are} not "
                "allowed to occur in the parameters table."
            )

        in_both = entities_in_condition_table & entities_in_parameter_table
        if in_both:
            is_or_are = "is" if len(in_both) == 1 else "are"
            return ValidationError(
                f"{in_both} {is_or_are} present in both "
                "the condition table and the parameter table."
            )

        return None


class CheckUnusedExperiments(ValidationTask):
    """A task to check for experiments that are not used in the measurement
    table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        used_experiments = {
            m.experiment_id
            for m in problem.measurements
            if m.experiment_id is not None
        }
        available_experiments = {e.id for e in problem.experiments}

        unused_experiments = available_experiments - used_experiments
        if unused_experiments:
            return ValidationWarning(
                f"Experiments {unused_experiments} are not used in the "
                "measurements table."
            )

        return None


class CheckUndefinedExperiments(ValidationTask):
    """A task to check for experiments that are used in the measurement
    table but not defined in the experiment table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        used_experiments = {
            m.experiment_id
            for m in problem.measurements
            if m.experiment_id is not None
        }
        available_experiments = {e.id for e in problem.experiments}

        if undefined_experiments := used_experiments - available_experiments:
            return ValidationWarning(
                f"Experiments {undefined_experiments} are used in the "
                "measurements table but are not defined in the experiments "
                "table."
            )

        return None


class CheckUnusedConditions(ValidationTask):
    """A task to check for conditions that are not used in the experiment
    table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        used_conditions = set(
            chain.from_iterable(
                p.condition_ids for e in problem.experiments for p in e.periods
            )
        )
        available_conditions = {c.id for c in problem.conditions}

        unused_conditions = available_conditions - used_conditions
        if unused_conditions:
            return ValidationWarning(
                f"Conditions {unused_conditions} are not used in the "
                "experiments table."
            )

        return None


class CheckUnusedPlaceholders(ValidationTask):
    """A task to check for placeholders that are not used in any formula.

    Observable placeholders may occur in the observable formula or the noise
    formula; noise placeholders may only occur in the noise formula.

    Unused placeholders are valid PEtab, but they still require override
    values in the measurement table, add complexity without any effect,
    and may indicate a typo in a formula. Therefore, a warning is issued.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        messages = []
        for o in problem.observables:
            obs_syms = _free_symbol_names(o.formula)
            noise_syms = _free_symbol_names(o.noise_formula)
            unused_obs = [
                str(p)
                for p in o.observable_placeholders
                if str(p) not in obs_syms | noise_syms
            ]
            unused_noise = [
                str(p)
                for p in o.noise_placeholders
                if str(p) not in noise_syms
            ]
            if unused_obs:
                messages.append(
                    f"Observable `{o.id}`: observable placeholders "
                    f"{_fmt_ids(unused_obs)} are not used in the observable "
                    "or noise formula."
                )
            if unused_noise:
                messages.append(
                    f"Observable `{o.id}`: noise placeholders "
                    f"{_fmt_ids(unused_noise)} are not used in the noise "
                    "formula."
                )

        if messages:
            messages.append(
                "Unused placeholders are allowed, but they have no effect and "
                "still require override values in the measurement table. "
                "Consider removing them."
            )
            return ValidationWarning("\n".join(messages))

        return None


def _fmt_ids(ids: list[str]) -> str:
    """Format IDs as a comma-separated list of backticked IDs."""
    return ", ".join(f"`{i}`" for i in ids)


def _free_symbol_names(expr: sp.Basic | None) -> set[str]:
    """Get the names of the free symbols in an expression."""
    if expr is None:
        return set()
    return {str(s) for s in expr.free_symbols}


class CheckInitialChangeSymbols(ValidationTask):
    """
    Check that changes of any first period of any experiment only refers to
    allowed symbols.

    The only allowed symbols are those that are present in the parameter table.
    """

    def run(self, problem: Problem) -> ValidationIssue | None:
        if not problem.experiments:
            return None

        if not problem.conditions:
            return None

        allowed_symbols = {p.id for p in problem.parameters}
        allowed_symbols.add(TIME_SYMBOL)
        # IDs of conditions that have already been checked
        valid_conditions = set()
        id_to_condition = {c.id: c for c in problem.conditions}
        # Conditions that only select array data have no changes to check
        array_data_condition_ids = (
            problem.extensions.sciml._get_array_data_condition_ids()
            if problem.extensions.sciml
            else set()
        )

        messages = []
        for experiment in problem.experiments:
            if not experiment.periods:
                continue

            first_period = experiment.sorted_periods[0]
            for condition_id in first_period.condition_ids:
                if condition_id in valid_conditions:
                    continue

                try:
                    condition = id_to_condition[condition_id]
                except KeyError:
                    if condition_id in array_data_condition_ids:
                        continue
                    messages.append(
                        f"Unable to validate changes for condition "
                        f"{condition_id} applied at the start of "
                        f"experiment {experiment.id}, as the condition "
                        "does not exist."
                    )
                    continue

                used_symbols = {
                    str(sym)
                    for change in condition.changes
                    for sym in change.target_value.free_symbols
                }
                invalid_symbols = used_symbols - allowed_symbols
                if invalid_symbols:
                    messages.append(
                        f"Condition {condition.id} is applied at the start of "
                        f"experiment {experiment.id}, and thus, its "
                        f"target value expressions must only contain "
                        f"symbols from the parameter table, or `time`. "
                        "However, it contains additional symbols: "
                        f"{invalid_symbols}. "
                    )
                else:
                    valid_conditions.add(condition_id)

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckPriorDistribution(ValidationTask):
    """A task to validate the prior distribution of a PEtab problem."""

    _num_pars: typing.ClassVar = {
        PriorDistribution.CAUCHY: 2,
        PriorDistribution.CHI_SQUARED: 1,
        PriorDistribution.EXPONENTIAL: 1,
        PriorDistribution.GAMMA: 2,
        PriorDistribution.LAPLACE: 2,
        PriorDistribution.LOG_LAPLACE: 2,
        PriorDistribution.LOG_NORMAL: 2,
        PriorDistribution.LOG_UNIFORM: 2,
        PriorDistribution.NORMAL: 2,
        PriorDistribution.RAYLEIGH: 1,
        PriorDistribution.UNIFORM: 2,
    }

    def run(self, problem: Problem) -> ValidationIssue | None:
        messages = []

        # The default uniform(lowerBound, upperBound) prior is improper for
        #  infinite bounds
        if problem.has_map_objective and (
            unbounded := problem._get_unbounded_ids_without_prior()
        ):
            messages.append(
                "If any estimated parameter has a prior, all estimated "
                "parameters with infinite bounds require an explicit proper "
                f"prior, but the following parameters have none: {unbounded}."
            )

        for parameter in problem.parameters:
            if parameter.prior_distribution is None:
                continue

            if parameter.prior_distribution not in PRIOR_DISTRIBUTIONS:
                messages.append(
                    f"Prior distribution `{parameter.prior_distribution}` "
                    f"for parameter `{parameter.id}` is not valid."
                )
                continue

            if (
                exp_num_par := self._num_pars[parameter.prior_distribution]
            ) != len(parameter.prior_parameters):
                messages.append(
                    f"Prior distribution `{parameter.prior_distribution}` "
                    f"for parameter `{parameter.id}` requires "
                    f"{exp_num_par} parameters, but got "
                    f"{len(parameter.prior_parameters)} "
                    f"({parameter.prior_parameters})."
                )

            # TODO: check distribution parameter domains more specifically
            try:
                if parameter.estimate and parameter.prior_dist is not None:
                    # .prior_dist fails for non-estimated parameters
                    _ = parameter.prior_dist.sample(1)
            except Exception as e:  # noqa BLE001
                messages.append(
                    f"Prior parameters `{parameter.prior_parameters}` "
                    f"for parameter `{parameter.id}` are invalid "
                    f"(hint: {e})."
                )

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckMeasurementModelId(ValidationTask):
    """Validate model IDs of measurements."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        messages = []
        available_models = {m.model_id for m in problem.models}

        for measurement in problem.measurements:
            if not measurement.model_id:
                if len(available_models) < 2:
                    # If there is only one model, it is not required to specify
                    # the model ID in the measurement table.
                    continue

                messages.append(
                    f"Measurement `{measurement}` does not have a model ID, "
                    "but there are multiple models available. "
                    "Please specify the model ID in the measurement table."
                )
                continue

            if measurement.model_id not in available_models:
                messages.append(
                    f"Measurement `{measurement}` has model ID "
                    f"`{measurement.model_id}` which does not match "
                    "any of the available models: "
                    f"{available_models}."
                )

        if messages:
            return ValidationError("\n".join(messages))

        return None


class CheckMappingTable(ValidationTask):
    """Validate the mapping table."""

    def run(self, problem: Problem) -> ValidationIssue | None:
        # Mapping table is optional
        if not problem.mappings:
            return None

        # Check that each id, across both the petabEntityId and
        # modelEntityId columns, occurs only once
        must_be_unique_ids = []
        for mapping in problem.mappings:
            petab_id = mapping.petab_id
            model_id = mapping.model_id

            if petab_id:
                must_be_unique_ids.append(petab_id)
            # Identity mappings are permitted for annotation
            if petab_id == model_id:
                continue
            if model_id:
                must_be_unique_ids.append(model_id)

        non_unique_ids = sorted(
            id_
            for id_, count in Counter(must_be_unique_ids).items()
            if count > 1
        )
        if non_unique_ids:
            return ValidationError(
                f"Mapping table contains non-unique IDs: {non_unique_ids}."
            )

        if undefined := set(_undefined_model_entity_ids(problem)):
            mappings = ", ".join(
                f"`{m.petab_id}` -> `{m.model_id}`"
                for m in problem.mappings
                if m.model_id in undefined
            )
            return ValidationError(
                "Mapping table refers to model entities that are not defined "
                f"in any model: {mappings}."
            )

        return None


def _get_override_values(problem: Problem) -> dict[str, set[str]]:
    """Get the parameter IDs used in ``observableParameters`` and
    ``noiseParameters`` of the measurement table.

    :returns: Mapping of each ID to the names of the columns it occurs in.
    """
    values = defaultdict(set)
    for m in problem.measurements:
        for column, overrides in (
            (OBSERVABLE_PARAMETERS, m.observable_parameters),
            (NOISE_PARAMETERS, m.noise_parameters),
        ):
            for p in overrides:
                if isinstance(p, sp.Symbol):
                    values[str(p)].add(column)
    return values


def _get_model_id_resolver(
    problem: Problem,
) -> typing.Callable[[str], str | None]:
    """Get a function that maps a PEtab ID to the ID of the model entity it
    refers to.

    The function returns the ID itself if it is a model entity, the target
    of its mapping-table alias if that is a model entity, and ``None``
    otherwise.
    """
    model = problem.model

    # built on first use; scanning the model can be expensive
    @functools.cache
    def get_lookups():
        is_model_entity = model._get_model_entity_checker()
        aliases = {
            m.petab_id: m.model_id
            for m in problem.mappings
            if m.model_id
            and (
                is_model_entity(m.model_id)
                # e.g., PySB species patterns
                or model.is_state_variable(m.model_id)
            )
        }
        return is_model_entity, aliases

    def resolve(petab_id: str) -> str | None:
        is_model_entity, aliases = get_lookups()
        if is_model_entity(petab_id):
            return petab_id
        return aliases.get(petab_id)

    return resolve


def _undefined_model_entity_ids(problem: Problem) -> list[str]:
    """Get the ``modelEntityId``\\ s that are not defined in any model.

    Returns an empty list if there is no model, or if any model does not
    support entity classification.
    """
    if not problem.models:
        return []
    mappings = problem.mappings
    if problem.extensions.sciml is not None:
        from .extensions.sciml_lint import get_nn_entity_petab_ids

        # references to neural network entities
        nn_entities = set().union(*get_nn_entity_petab_ids(problem))
        mappings = [m for m in mappings if m.petab_id not in nn_entities]

    undefined = list(dict.fromkeys(m.model_id for m in mappings if m.model_id))
    for model in problem.models:
        if not undefined:
            break
        try:
            defined = {e.id for e in model._iter_entities(undefined)}
        except NotImplementedError:
            return []
        undefined = [id_ for id_ in undefined if id_ not in defined]
    return undefined


def get_valid_parameters_for_parameter_table(
    problem: Problem,
) -> set[str]:
    """
    Get the set of parameters which may be present inside the parameter table

    :param problem: The PEtab problem

    Returns:
        Set of parameter IDs which PEtab allows to be present in the
        parameter table.
    """
    # - grab all allowed model parameters
    # - grab corresponding names from mapping table
    # - grab all output parameters defined in {observable,noise}Formula
    # - grab all parameters from measurement table
    # - grab all parametric overrides from condition table
    # - remove parameters for which condition table columns exist
    # - remove placeholder parameters
    #   (only partial overrides are not supported)

    # must not go into parameter table
    invalid = set(get_placeholders(problem))

    # condition table targets
    invalid |= {
        change.target_id
        for cond in problem.conditions
        for change in cond.changes
    }

    # don't use sets here, to have deterministic ordering,
    #  e.g., for creating parameter tables
    parameter_ids = OrderedDict.fromkeys(
        p
        for p in problem.model.get_valid_parameters_for_parameter_table()
        if p not in invalid
    )

    for mapping in problem.mappings:
        if mapping.model_id and mapping.model_id in parameter_ids:
            parameter_ids[mapping.petab_id] = None

    if problem.extensions.sciml is not None:
        for mapping in problem.mappings:
            if mapping.petab_id not in invalid:
                parameter_ids[mapping.petab_id] = None

    # add output parameters from observable table
    output_parameters = problem.get_output_parameters()
    for p in output_parameters:
        if p not in invalid:
            parameter_ids[p] = None

    # Append parameters from measurement table, unless they are condition
    #  targets or model entities that must not be in the parameter table
    model_parameter_ids = set(
        problem.model.get_valid_parameters_for_parameter_table()
    )
    resolve_model_id = _get_model_id_resolver(problem)
    for override_id in _get_override_values(problem):
        if override_id in invalid:
            continue
        if override_id not in model_parameter_ids and (
            (model_id := resolve_model_id(override_id)) is not None
            and model_id not in model_parameter_ids
        ):
            continue
        parameter_ids[override_id] = None

    # Append parameter overrides from condition table
    for ct in problem.condition_tables:
        for p in ct.free_symbols:
            if (str_p := str(p)) != TIME_SYMBOL:
                parameter_ids[str_p] = None

    return set(parameter_ids.keys())


def get_required_parameters_for_parameter_table(
    problem: Problem,
) -> set[str]:
    """
    Get the set of parameters that need to go into the parameter table

    Arguments:
        problem: The PEtab problem
    Returns:
        Set of parameter IDs which PEtab requires to be present in the
        parameter table. That is all {observable,noise}Parameters from the
        measurement table as well as all parametric condition table overrides
        that are not defined in the model (directly or via the mapping
        table).
    """
    parameter_ids = set()
    condition_targets = {
        change.target_id
        for cond in problem.conditions
        for change in cond.changes
    }

    # Add output parameters except for placeholders
    for formula_type, placeholder_sources in (
        (
            # Observable formulae
            {"observable": True, "noise": False},
            # can only contain observable placeholders
            {"noise": False, "observable": True},
        ),
        (
            # Noise formulae
            {"observable": False, "noise": True},
            # can contain noise and observable placeholders
            {"noise": True, "observable": True},
        ),
    ):
        output_parameters = problem.get_output_parameters(
            **formula_type,
        )
        placeholders = get_placeholders(
            problem,
            **placeholder_sources,
        )
        parameter_ids.update(
            p for p in output_parameters if p not in placeholders
        )

    # Add condition table parametric overrides unless already defined in the
    #  model, directly or via a mapping table alias
    resolve_model_id = _get_model_id_resolver(problem)
    parameter_ids.update(
        str(p)
        for ct in problem.condition_tables
        for p in ct.free_symbols
        if str(p) != TIME_SYMBOL and resolve_model_id(str(p)) is None
    )

    # Parameters that are overridden via the condition table are not allowed
    parameter_ids -= condition_targets

    # Override values must be in the parameter table, also if they are
    #  condition targets or model entities other than parameters. Such values
    #  make the problem invalid; CheckAllParametersPresentInParameterTable
    #  reports them.
    parameter_ids |= _get_override_values(problem).keys()

    if problem.extensions.sciml is not None:
        from .extensions.sciml_lint import get_nn_entity_petab_ids

        hybridization_targets = {
            hyb.target_id for hyb in problem.extensions.sciml.hybridizations
        }
        parameter_ids -= hybridization_targets
        hybridization_target_values = {
            str(hyb.target_value)
            for hyb in problem.extensions.sciml.hybridizations
        }
        parameter_ids -= hybridization_target_values

        # NN outputs should not appear in the parameters table.
        _, nn_outputs, _ = get_nn_entity_petab_ids(problem)
        parameter_ids -= set(nn_outputs)

    return parameter_ids


def get_placeholders(
    problem: Problem,
    observable: bool = True,
    noise: bool = True,
) -> list[str]:
    """Get all placeholder parameters from observable table observableFormulas
    and noiseFormulas.

    Arguments:
        problem: The PEtab problem
        observable: Include parameters from observableFormulas
        noise: Include parameters from noiseFormulas

    Returns:
        List of placeholder parameters from observable table observableFormulas
        and noiseFormulas.
    """
    # collect placeholder parameters overwritten by
    # {observable,noise}Parameters
    placeholders = []
    for o in problem.observables:
        if observable:
            placeholders.extend(map(str, o.observable_placeholders))
        if noise:
            placeholders.extend(map(str, o.noise_placeholders))

    from ..v1.core import unique_preserve_order

    return unique_preserve_order(placeholders)


#: Validation tasks that should be run on any PEtab problem
default_validation_tasks = [
    CheckProblemConfig(),
    CheckModel(),
    CheckUniquePrimaryKeys(),
    CheckMeasurementModelId(),
    CheckMeasuredObservablesDefined(),
    CheckPosLogMeasurements(),
    CheckOverridesMatchPlaceholders(),
    CheckValidConditionTargets(),
    CheckExperimentTable(),
    CheckExperimentConditionsExist(),
    CheckUndefinedExperiments(),
    CheckGloballyUniqueIds(),
    CheckPlaceholdersOnlyUsedInOwnObservable(),
    CheckAllParametersPresentInParameterTable(),
    CheckValidParameterInConditionOrParameterTable(),
    CheckModelEntityEligibility(),
    CheckUnusedExperiments(),
    CheckUnusedConditions(),
    CheckUnusedPlaceholders(),
    CheckPriorDistribution(),
    CheckInitialChangeSymbols(),
    CheckMappingTable(),
]

_SCIML_TASK_NAMES = (
    "CheckArrayDataFiles",
    "CheckHybridizationTable",
    "CheckNeuralNetworkModel",
    "CheckSciMLConditionTable",
    "CheckSciMLParameterTable",
)


def _import_sciml_lint():
    """Import :mod:`petab.v2.extensions.sciml_lint`.

    Return ``None`` if ``petab_sciml`` is not installed.
    """
    try:
        from .extensions import sciml_lint
    except ModuleNotFoundError as e:
        if e.name == "petab_sciml":
            return None
        raise
    return sciml_lint


def __getattr__(name: str):
    """Resolve the SciML validation tasks on first access.

    This avoids importing ``petab_sciml`` (and its dependencies) unless
    needed.
    """
    if name in _SCIML_TASK_NAMES:
        if (sciml_lint := _import_sciml_lint()) is None:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r} "
                "(requires petab_sciml)"
            )
        value = getattr(sciml_lint, name)
    elif name == "sciml_validation_tasks":
        if (sciml_lint := _import_sciml_lint()) is None:
            value = default_validation_tasks
        else:
            value = default_validation_tasks + [
                sciml_lint.CheckNeuralNetworkModel(),
                sciml_lint.CheckHybridizationTable(),
                sciml_lint.CheckSciMLConditionTable(),
                sciml_lint.CheckArrayDataFiles(),
                sciml_lint.CheckSciMLParameterTable(),
            ]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # cache, so that later accesses return the same object
    globals()[name] = value
    return value


def __dir__():
    return sorted(
        set(globals()) | set(_SCIML_TASK_NAMES) | {"sciml_validation_tasks"}
    )
