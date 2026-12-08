"""Conversion of PEtab problems."""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable
from copy import deepcopy

import libsbml
import sympy as sp
from sbmlmath import (
    CFunction,
    CSymbol,
    Delay,
    RateOf,
    TimeSymbol,
    sbml_math_to_sympy,
    set_math,
)

from .assignments_to_experiments import (
    DEFAULT_EXPERIMENT_ID,
    assignments_to_experiments,
)
from .C import TIME_SYMBOL
from .core import (
    Change,
    Condition,
    ConditionTable,
    Experiment,
    ExperimentPeriod,
    Problem,
)
from .math import petab_symbol
from .models._sbml_utils import (
    add_sbml_parameter,
    check,
    set_initial_assignment,
)
from .models.sbml_model import SbmlModel

__all__ = [
    "DEFAULT_EXPERIMENT_ID",
    "ExperimentsToSbmlConverter",
    "assignments_to_experiments",
]

logger = logging.getLogger(__name__)


def _csymbol_function_calls(
    expr: sp.Basic, function: type[CFunction]
) -> list[sp.Function]:
    """The calls of the given SBML csymbol function (e.g., ``rateOf``) in
    the given expression.

    The function is identified by its definition URL, since parsed calls
    are only instances of the respective ``CFunction`` subclass if the
    ``<csymbol>`` has the default name.
    """
    return [
        call
        for call in expr.atoms(sp.Function)
        if getattr(call.func, "definition_url", None)
        == function.DEFINITION_URL
    ]


def _contains_ast_type(node: libsbml.ASTNode, ast_type: int) -> bool:
    """Whether the given AST contains a node of the given type."""
    return node.getType() == ast_type or any(
        _contains_ast_type(node.getChild(i), ast_type)
        for i in range(node.getNumChildren())
    )


def _local_parameter_ids(kinetic_law: libsbml.KineticLaw) -> set[str]:
    """IDs of the local parameters of the given kinetic law, which shadow
    global entities with the same IDs in its math."""
    return {
        parameter.getId()
        for parameter in (
            *kinetic_law.getListOfLocalParameters(),
            *kinetic_law.getListOfParameters(),
        )
    }


def _petab_to_sbml_math(expr: sp.Basic) -> sp.Basic:
    """Convert a PEtab math expression for SBML math export via `sbmlmath`.

    Currently, this only replaces the PEtab ``time`` symbol by the SBML
    time csymbol.
    """
    return expr.subs(
        {
            s: TimeSymbol(TIME_SYMBOL)
            for s in expr.free_symbols
            if s.name == TIME_SYMBOL and not isinstance(s, CSymbol)
        }
    )


class ExperimentsToSbmlConverter:
    """Convert PEtab experiments to SBML.

    For an SBML-model-based PEtab problem, this class converts the PEtab
    experiments to initial assignments and events as far as possible.

    If the model already contains events, the events implementing the PEtab
    condition changes are added with a higher priority than the pre-existing
    events, so that these changes are applied before any pre-existing
    assignments.
    This requires that all event priorities in the original model are numeric
    constants.
    If exactly one pre-existing event has no priority, it is assigned a
    priority lower than all other priorities in the model.
    If multiple events have no priority, their order relative to the
    condition-change events is undefined, unless ``default_priority`` is
    provided.

    The PEtab problem must not contain any identifiers starting with
    ``_petab``.

    All periods and condition changes that are represented by initial
    assignments or events will be removed from the condition table.
    Each experiment will have at most one period with a start time of ``-inf``
    and one period with a finite start time. The associated changes with
    these periods are only the pre-equilibration indicator
    (if necessary), the experiment indicator parameter (if the experiment
    has any changes encoded in the model), the changes that set
    *condition parameters*, and the changes of the parameters selected by
    ``keep_target`` (see :meth:`__init__`).

    A condition parameter is an SBML parameter that nothing in the model
    changes, i.e., that is either constant (``constant="true"``), or not
    the target of any rule or event assignment and not referenced by any
    algebraic rule. It must not have an initial assignment, must neither be
    in the parameter table nor in the mapping table, nor be an observable or
    noise placeholder, and must be changed only in the first period of an
    experiment (the pre-equilibration period, if there is one), and only to
    numbers.
    Its value is constant per experiment, like a column of a PEtab v1
    condition table, so its changes are kept as conditions of the first
    period (and, for an experiment with pre-equilibration, of both kept
    periods, since the value set at the start persists).
    Encoding them in the model would add a branch per experiment to the
    initial assignment of every such parameter.

    A constant species is handled the same way, if it meets the same
    criteria and its initial value in the model is a number.
    It gets a new parameter ``_petab_initial_value_<species ID>`` that holds
    its initial value, and the initial assignment
    ``<species ID> = _petab_initial_value_<species ID>``. The changes of the
    species are kept as changes of that parameter.
    The initial value of a concentration-based species that is given as an
    amount, or vice versa, depends on the size of its compartment. It is a
    number only if that compartment is constant, has a size, has no initial
    assignment and is not changed by any condition.

    Changes of other parameters, of non-constant species, and of
    compartments are encoded in the model, unless they are selected by
    ``keep_target`` (see :meth:`__init__`).
    """

    #: Prefix of the parameters that hold the initial value of a species
    #: whose changes are kept in the condition table.
    INITIAL_VALUE_PREFIX = "_petab_initial_value_"

    #: ID of the parameter that indicates whether the model is in
    #  the pre-equilibration phase (1) or not (0).
    PREEQ_INDICATOR = "_petab_preequilibration_indicator"

    #: The condition ID of the condition that sets the
    #: pre-equilibration indicator to 1.
    CONDITION_ID_PREEQ_ON = "_petab_preequilibration_on"

    #: The condition ID of the condition that sets the
    #: pre-equilibration indicator to 0.
    CONDITION_ID_PREEQ_OFF = "_petab_preequilibration_off"

    def __init__(
        self,
        problem: Problem,
        default_priority: float | None = None,
        keep_target: Callable[[str], bool] | None = None,
    ):
        """Initialize the converter.

        :param problem: The PEtab problem to convert.
            This will not be modified.
        :param default_priority: The priority value to apply to any events that
            preexist in the model and do not have a priority set.

            In SBML, for event assignments that are to be applied at the same
            simulation time, the order of event execution is determined by the
            priority of the respective events.
            For events without priority, the order is undefined.
            See SBML specs for details.
            To ensure that the condition-change events are executed before
            any other events, all events should have a priority set.
            Note that, according to the SBML specs, events with equal
            priorities that are executed simultaneously must be executed in
            random order.
            If ``None``, a priority is only assigned automatically if exactly
            one pre-existing event has no priority.
        :param keep_target: Selects further SBML parameters whose changes
            are kept in the condition table.

            This is for tools that can apply more changes than those of
            condition parameters (see the class docstring), e.g., different
            values in pre-equilibration and main period, or values that
            refer to problem parameters.
            A parameter for which this returns ``True`` is kept if

            * nothing in the model or the PEtab problem assigns it, as for
              condition parameters (e.g., rules, events, initial
              assignments, the parameter or mapping table),
            * it is changed only in the pre-equilibration period and the
              first main period of any experiment, and only to values that
              depend on nothing but parameters of the parameter table that
              the model doesn't change (by rules, events, or initial
              assignments),
            * no value of a change that is encoded in the model depends on
              it, and
            * if its value differs between the pre-equilibration and the main
              period of any experiment: no initial assignment, no event
              trigger, no argument of ``delay``, and no size of a
              compartment that contains concentration-based species depends
              on it.
              Encoded in the model, the value would jump at the start of the
              main period, which may re-evaluate an initial assignment
              (tools may implement initial assignments of parameters as
              functions of the parameters they read), trigger an event,
              change delayed values, or change species concentrations,
              depending on how the tool applies the main-period value.

            Dependencies are followed through assignment rules, algebraic
            rules, reaction rates, ``rateOf``, and compartment sizes of
            concentration-based species. They are checked conservatively,
            across all experiments and periods.

            For each experiment and kept period, its effective value is
            written to the condition table, i.e., a value set in the
            pre-equilibration period persists into the main period.
            Values that are equal in both periods are written to the
            experiment's condition that both periods share, others to
            ``_petab_preequilibration_condition_<experiment ID>`` and
            ``_petab_main_condition_<experiment ID>``.
            The values are kept as they are. The tool is responsible for
            evaluating them, and for applying a main-period value at the
            start of the main period without re-evaluating initial
            assignments.
        """
        if len(problem.models) > 1:
            #  https://github.com/PEtab-dev/libpetab-python/issues/392
            raise NotImplementedError(
                "Only single-model PEtab problems are supported."
            )
        if not isinstance(problem.model, SbmlModel):
            raise TypeError("Only SBML models are supported.")

        self._original_problem = problem
        self._new_problem = deepcopy(self._original_problem)

        self._model: libsbml.Model = self._new_problem.model.sbml_model
        self._preeq_indicator = self.PREEQ_INDICATOR

        sciml = self._new_problem.extensions.sciml
        self._array_data_condition_ids = (
            sciml._get_array_data_condition_ids() if sciml else set()
        )

        # The parameters and species whose changes stay in the condition
        #  table, see the class docstring. Set by `convert`.
        self._condition_parameters: set[str] = set()
        # species ID -> its initial value, for the species among them
        self._initial_values: dict[str, float] = {}
        # experiment ID -> the changes shared by its kept periods: the
        #  experiment indicator (if needed), the changes of condition
        #  parameters, and the changes of the targets selected by
        #  `keep_target` that are equal in both kept periods
        self._experiment_changes: dict[str, list[Change]] = {}
        # The parameters selected by `keep_target` whose changes stay in
        #  the condition table. Set by `convert`.
        self._keep_target = keep_target
        self._kept_targets: set[str] = set()
        # condition ID -> changes, for the period-specific conditions of
        #  kept targets
        self._period_changes: dict[str, list[Change]] = {}
        # see `_get_dependencies`
        self._dependency_definitions: dict[str, set[str]] | None = None
        # see `_get_changes_for_period`
        self._condition_changes: dict[str, list[Change]] | None = None

        # The maximum event priority that was found in the unprocessed model.
        self._max_event_priority = None
        # The priority that will be used for the condition-change events.
        self._petab_event_priority = None
        self._default_priority = default_priority
        self._preprocess()

    @staticmethod
    def _get_experiment_indicator_condition_id(experiment_id: str) -> str:
        """Get the condition ID for the experiment indicator parameter."""
        return f"_petab_experiment_condition_{experiment_id}"

    @staticmethod
    def _get_period_condition_id(
        experiment_id: str, is_preequilibration: bool
    ) -> str:
        """Get the ID of the condition with the period-specific values of
        the targets selected by `keep_target`."""
        if is_preequilibration:
            return f"_petab_preequilibration_condition_{experiment_id}"
        return f"_petab_main_condition_{experiment_id}"

    def _preprocess(self) -> None:
        """Check whether we can handle the given problem and store some model
        information."""
        model = self._model
        # try to upgrade the SBML model if necessary
        if (
            model.getLevel() < 3
            and not model.getSBMLDocument().setLevelAndVersion(3, 2)
        ):
            raise ValueError(
                "Cannot handle SBML models with SBML level < 3, "
                "because they do not support initial values for event "
                "triggers and automatic upconversion of the model failed."
            )

        # Apply default priority to all events that do not have a priority
        if self._default_priority is not None:
            for event in model.getListOfEvents():
                if not self._has_priority(event):
                    priority = event.createPriority()
                    priority.setMath(
                        libsbml.parseL3Formula(str(self._default_priority))
                    )
        else:
            self._auto_assign_priority(self._get_event_priorities())

        # Track the maximum priority used so far
        event_priorities = self._get_event_priorities()
        for event_id, priority in event_priorities.items():
            if math.isnan(priority) or priority == math.inf:
                warnings.warn(
                    f"Event `{event_id}` has priority {priority}. "
                    "The condition-change events cannot be assigned a "
                    "higher priority. Make sure that this event cannot "
                    "trigger at the time of a PEtab condition change, "
                    "otherwise simulation results may be incorrect.",
                    stacklevel=1,
                )
        if non_nan := [
            p for p in event_priorities.values() if not math.isnan(p)
        ]:
            self._max_event_priority = max(0, *non_nan)

        self._petab_event_priority = (
            self._max_event_priority + 1
            if self._max_event_priority is not None
            else None
        )

        for event in model.getListOfEvents():
            # Check for undefined event priorities and warn
            if (prio := event.getPriority()) and prio.getMath() is None:
                warnings.warn(
                    f"Event `{event.getId()}` has no priority set. "
                    "Make sure that this event cannot trigger at the time of "
                    "a PEtab condition change, otherwise the behavior is "
                    "undefined. To avoid this warning, see the "
                    "`default_priority` parameter of "
                    f"{self.__class__.__name__}.",
                    stacklevel=1,
                )

            # Check for useValuesFromTrigger time
            if event.getUseValuesFromTriggerTime():
                # Non-PEtab-condition-change events must be executed *after*
                #  PEtab condition changes have been applied, based on the
                #  updated model state. This would be violated by
                #  useValuesFromTriggerTime=true.
                warnings.warn(
                    f"Event `{event.getId()}` has "
                    "`useValuesFromTriggerTime=true'. "
                    "Make sure that this event cannot trigger at the time of "
                    "a PEtab condition change, or consider changing "
                    "`useValuesFromTriggerTime' to `false'. Otherwise "
                    "simulation results may be incorrect.",
                    stacklevel=1,
                )

    @staticmethod
    def _has_priority(event: libsbml.Event) -> bool:
        """Check whether the given event has a priority expression."""
        return (
            event.isSetPriority() and event.getPriority().getMath() is not None
        )

    def _get_event_priorities(self) -> dict[str, float]:
        """Get the priorities of all events that have a priority.

        :return: Mapping of event IDs to priorities.
        :raises NotImplementedError: If any priority is not constant.
        """
        event_priorities = {}
        for ev in self._model.getListOfEvents():
            if not self._has_priority(ev):
                continue
            event_id = ev.getId() or str(ev)
            priority = sbml_math_to_sympy(ev.getPriority())
            if priority.free_symbols:
                # We'd need to find the maximum priority of all events,
                #  which is challenging/impossible to do in general.
                raise NotImplementedError(
                    f"Event `{event_id}` has a non-constant priority: "
                    f"{priority}. This is currently not supported."
                )
            event_priorities[event_id] = float(priority)
        return event_priorities

    def _auto_assign_priority(
        self, event_priorities: dict[str, float]
    ) -> None:
        """Assign a priority to a single unprioritized pre-existing event.

        If exactly one pre-existing event has no priority, and no other
        event has priority ``-inf`` or ``NaN``, the unprioritized event is
        assigned a priority lower than any other finite priority in the
        model.
        Without priority, the order of this event with respect to all other
        events is undefined, so assigning a priority only selects one of the
        admissible orders. A distinct priority cannot create ties, which
        would require random execution order (SBML L3V2 §4.12.3). This allows
        executing the condition-change events before this event.

        If more than one event has no priority, no priority is assigned,
        since this would impose an arbitrary order on them if they are
        executed simultaneously.

        :param event_priorities: The priorities of all prioritized events.
        """
        unprioritized = [
            ev
            for ev in self._model.getListOfEvents()
            if not self._has_priority(ev)
        ]
        if len(unprioritized) != 1:
            return

        priorities = event_priorities.values()
        if any(math.isnan(p) or p == -math.inf for p in priorities):
            # no distinct lower priority available
            return

        value = min((p for p in priorities if p != math.inf), default=1) - 1
        event = unprioritized[0]
        priority = event.createPriority()
        set_math(priority, value)
        logger.debug(
            "Assigned priority %s to event `%s` to ensure that the "
            "condition-change events are executed before this event.",
            value,
            event.getId(),
        )

    def convert(self) -> Problem:
        """Convert the PEtab experiments to SBML events.

        :return: The converted PEtab problem.
        """
        unassigned = self._get_unassigned_entities()
        self._condition_parameters = self._get_condition_parameters(unassigned)
        self._kept_targets = self._get_kept_targets(unassigned)
        self._add_initial_value_parameters()

        self._add_preequilibration_indicator()

        # Collect values for initial assignments for the different experiments.
        #  All expressions must be combined into a single initial assignment
        #  per target.
        # target_id -> [(experiment_indicator, target_value), ...]
        period0_assignments: dict[str, list[tuple[str, sp.Basic]]] = {}
        for experiment in self._new_problem.experiments:
            self._convert_experiment(experiment, period0_assignments)

        self._create_initial_assignments(period0_assignments)

        self._add_indicators_to_conditions()

        validation_results = self._new_problem.validate()
        validation_results.log()

        return self._new_problem

    def _get_unassigned_entities(self) -> set[str]:
        """IDs of the parameters and constant species that nothing in the
        model or the PEtab problem assigns.

        That is, constant parameters and species, and non-constant
        parameters that are not the target of any rule or event assignment
        and not referenced by any algebraic rule, without initial assignment,
        that are not in the parameter or mapping table and not an observable
        or noise placeholder.
        """
        model = self._model
        problem = self._new_problem

        used_by_problem = {parameter.id for parameter in problem.parameters}
        for mapping in problem.mappings:
            used_by_problem.add(mapping.petab_id)
            if mapping.model_id:
                used_by_problem.add(mapping.model_id)
        for observable in problem.observables:
            used_by_problem |= {
                str(placeholder)
                for placeholder in (
                    *observable.observable_placeholders,
                    *observable.noise_placeholders,
                )
            }

        # Non-constant parameters qualify if nothing in the model changes
        #  them.
        assigned = self._get_assigned_entities()

        # Constant parameters and species qualify, since SBML does not allow
        #  rules or event assignments for constant entities. All of them may
        #  have initial assignments.
        initially_assigned = {
            ia.getSymbol() for ia in model.getListOfInitialAssignments()
        }
        unassigned = {
            element.getId()
            for element in (
                *model.getListOfParameters(),
                *model.getListOfSpecies(),
            )
            if element.getConstant()
        } | {
            parameter.getId()
            for parameter in model.getListOfParameters()
            if parameter.getId() not in assigned
        }
        return unassigned - (initially_assigned | used_by_problem)

    def _get_assigned_entities(self) -> set[str]:
        """IDs of the entities that the model may change during simulation.

        That is, targets of rules and event assignments, and all entities an
        algebraic rule refers to, since it may determine any non-constant
        one of them.
        """
        model = self._model
        assigned = {
            rule.getVariable()
            for rule in model.getListOfRules()
            if not rule.isAlgebraic()
        } | {
            event_assignment.getVariable()
            for event in model.getListOfEvents()
            for event_assignment in event.getListOfEventAssignments()
        }
        for rule in model.getListOfRules():
            if rule.isAlgebraic() and rule.isSetMath():
                assigned |= {
                    str(symbol)
                    for symbol in sbml_math_to_sympy(rule).free_symbols
                }
        return assigned

    def _get_condition_parameters(self, unassigned: set[str]) -> set[str]:
        """IDs of the parameters whose changes stay in the condition table.

        See the class docstring for the criteria.

        :param unassigned: The result of :meth:`_get_unassigned_entities`.
        """
        model = self._model
        problem = self._new_problem
        initially_assigned = {
            ia.getSymbol() for ia in model.getListOfInitialAssignments()
        }
        candidates = set(unassigned)

        targets = set()
        for experiment in problem.experiments:
            for i_period, period in enumerate(experiment.sorted_periods):
                if self._is_array_data_period(period):
                    # set by array data, not converted
                    continue
                for change in self._get_changes_for_period(period):
                    targets.add(change.target_id)
                    if change.target_id in candidates and (
                        i_period > 0 or not change.target_value.is_number
                    ):
                        candidates.discard(change.target_id)

        # only what conditions change
        candidates &= targets

        # A species needs a numeric initial value for its parameter. The
        #  value of a concentration-based species given by an amount, or
        #  vice versa, depends on its compartment, which must then have a
        #  fixed size.
        fixed_sizes = {
            petab_symbol(compartment.getId()): sp.Float(compartment.getSize())
            for compartment in model.getListOfCompartments()
            if compartment.getConstant()
            and compartment.isSetSize()
            and compartment.getId() not in initially_assigned
            and compartment.getId() not in targets
        }
        self._initial_values = {}
        for species_id in sorted(candidates):
            if (species := model.getSpecies(species_id)) is None:
                continue
            value = self._initial_value_from_element(species).xreplace(
                fixed_sizes
            )
            if value.is_number:
                self._initial_values[species_id] = float(value)
            else:
                candidates.discard(species_id)
        return candidates

    def _add_initial_value_parameters(self) -> None:
        """Add the parameters that hold the initial values of the species
        whose changes stay in the condition table, and assign them to the
        species."""
        model = self._model
        for species_id, value in self._initial_values.items():
            par_id = self._condition_target(species_id)
            if model.getElementBySId(par_id) is not None:
                raise ValueError(
                    f"The model has entity with ID `{par_id}`. "
                    "IDs starting with `petab_` are reserved for "
                    f"{self.__class__.__name__} and should not be used in "
                    "the model."
                )
            add_sbml_parameter(model, id_=par_id, constant=True, value=value)
            set_initial_assignment(model, species_id, petab_symbol(par_id))

    def _condition_target(self, target_id: str) -> str:
        """The ID that a kept change of `target_id` sets: the parameter
        holding the initial value of a species, or the parameter itself."""
        if target_id in self._initial_values:
            return f"{self.INITIAL_VALUE_PREFIX}{target_id}"
        return target_id

    def _is_array_data_period(self, period: ExperimentPeriod) -> bool:
        """Whether the period's conditions are set by array data, which
        are not converted."""
        return bool(self._array_data_condition_ids) and set(
            period.condition_ids
        ).issubset(self._array_data_condition_ids)

    def _kept_period_values(
        self, experiment: Experiment, target_ids: set[str]
    ) -> tuple[dict[str, sp.Basic] | None, dict[str, sp.Basic] | None]:
        """The effective values of the given targets in the
        pre-equilibration period and in the first main period of an
        experiment.

        :return: The values for the pre-equilibration period (``None`` if
            there is none) and for the first main period (``None`` if there
            is none). Values set in the pre-equilibration period persist
            into the main period.
        """
        preeq_values = {} if experiment.has_preequilibration else None
        main_values = None
        for i_period, period in enumerate(experiment.sorted_periods):
            if i_period > int(experiment.has_preequilibration):
                break
            values = {}
            if not self._is_array_data_period(period):
                for change in self._get_changes_for_period(period):
                    if change.target_id in target_ids:
                        values[change.target_id] = change.target_value
            if period.is_preequilibration:
                preeq_values = values
            else:
                main_values = {**(preeq_values or {}), **values}
        return preeq_values, main_values

    @staticmethod
    def _values_equal(a: sp.Basic | None, b: sp.Basic | None) -> bool:
        """Whether two target values are equal (``None``: not set)."""
        if a is None or b is None:
            return a is b
        return a == b or (a - b).is_zero is True

    def _get_changes_for_period(
        self, period: ExperimentPeriod
    ) -> list[Change]:
        """Get the changes of all conditions of the given period.

        Like :meth:`Problem.get_changes_for_period`, but with a cached
        condition lookup, since there may be many conditions.
        """
        if self._condition_changes is None:
            self._condition_changes = {
                condition.id: condition.changes
                for condition in self._new_problem.conditions
            }
        return [
            change
            for condition_id in period.condition_ids
            for change in self._condition_changes[condition_id]
        ]

    def _get_math_dependencies(
        self, expr: sp.Basic, local_ids: set[str] = frozenset()
    ) -> set[str]:
        """IDs of the entities that an SBML math expression reads, including,
        for ``rateOf(x)``, the entities that determine the rate of ``x``.

        :param local_ids: IDs that refer to local parameters in ``expr``.
        """
        model = self._model
        dependencies = {
            str(symbol) for symbol in expr.free_symbols
        } - local_ids
        for rate_of in _csymbol_function_calls(expr, RateOf):
            entity_id = str(rate_of.args[0])
            if (rule := model.getRateRuleByVariable(entity_id)) is not None:
                dependencies |= self._get_element_dependencies(rule)
            if (species := model.getSpecies(entity_id)) is not None:
                # the rate of a concentration depends on the rate of the
                #  compartment size; conversion factors scale reaction rates
                compartment_id = species.getCompartment()
                dependencies.add(compartment_id)
                if (
                    rule := model.getRateRuleByVariable(compartment_id)
                ) is not None:
                    dependencies |= self._get_element_dependencies(rule)
                for owner in (species, model):
                    if owner.isSetConversionFactor():
                        dependencies.add(owner.getConversionFactor())
                for reaction in model.getListOfReactions():
                    for reference in (
                        *reaction.getListOfReactants(),
                        *reaction.getListOfProducts(),
                    ):
                        if reference.getSpecies() == entity_id:
                            dependencies.add(reaction.getId())
                            if reference.isSetId():
                                dependencies.add(reference.getId())
        return dependencies

    def _get_element_dependencies(self, element: libsbml.SBase) -> set[str]:
        """Like :meth:`_get_math_dependencies`, for the math of an SBML
        element, which may be unset."""
        if not element.isSetMath():
            return set()
        return self._get_math_dependencies(sbml_math_to_sympy(element))

    def _get_dependencies(self, entity_ids: set[str]) -> set[str]:
        """The given entities and the IDs of all entities their values
        depend on, via assignment rules, algebraic rules, reaction rates
        (reaction IDs), ``rateOf``, and compartment sizes (for
        concentration-based species).
        """
        if (definitions := self._dependency_definitions) is None:
            model = self._model
            definitions = {}
            for rule in model.getListOfRules():
                if rule.isAssignment():
                    definitions.setdefault(rule.getVariable(), set()).update(
                        self._get_element_dependencies(rule)
                    )
            for reaction in model.getListOfReactions():
                if (
                    reaction.isSetKineticLaw()
                    and (kinetic_law := reaction.getKineticLaw()).isSetMath()
                ):
                    definitions.setdefault(reaction.getId(), set()).update(
                        self._get_math_dependencies(
                            sbml_math_to_sympy(kinetic_law),
                            local_ids=_local_parameter_ids(kinetic_law),
                        )
                    )
            # an algebraic rule may determine any non-constant entity it
            #  refers to, from all others
            for rule in model.getListOfRules():
                if rule.isAlgebraic():
                    symbols = self._get_element_dependencies(rule)
                    for symbol in symbols:
                        definitions.setdefault(symbol, set()).update(symbols)
            for species in model.getListOfSpecies():
                if not species.getHasOnlySubstanceUnits():
                    definitions.setdefault(species.getId(), set()).add(
                        species.getCompartment()
                    )
            self._dependency_definitions = definitions
        dependencies = set()
        to_visit = list(entity_ids)
        while to_visit:
            if (entity_id := to_visit.pop()) in dependencies:
                continue
            dependencies.add(entity_id)
            to_visit.extend(definitions.get(entity_id, ()))
        return dependencies

    def _get_kept_targets(self, unassigned: set[str]) -> set[str]:
        """IDs of the parameters selected by `keep_target` whose changes
        stay in the condition table.

        See the documentation of `keep_target` in :meth:`__init__` for the
        criteria.

        :param unassigned: The result of :meth:`_get_unassigned_entities`.
        """
        if self._keep_target is None:
            return set()

        model = self._model
        problem = self._new_problem
        changes = [
            (experiment, i_period, change)
            for experiment in problem.experiments
            for i_period, period in enumerate(experiment.sorted_periods)
            if not self._is_array_data_period(period)
            for change in self._get_changes_for_period(period)
        ]
        candidates = {
            target_id
            for target_id in {change.target_id for _, _, change in changes}
            if target_id in unassigned
            and target_id not in self._condition_parameters
            and model.getParameter(target_id) is not None
            and self._keep_target(target_id)
        }

        # only changed in the pre-equilibration and the first main period,
        #  to values that only depend on parameters of the parameter table
        #  that the model doesn't change or initialize
        constant_ids = {
            parameter.getId()
            for parameter in model.getListOfParameters()
            if parameter.getConstant()
        }
        static_parameter_ids = (
            {parameter.id for parameter in problem.parameters}
            - (self._get_assigned_entities() - constant_ids)
            - {ia.getSymbol() for ia in model.getListOfInitialAssignments()}
        )
        for experiment, i_period, change in changes:
            if change.target_id in candidates and (
                i_period > int(experiment.has_preequilibration)
                or {str(symbol) for symbol in change.target_value.free_symbols}
                - static_parameter_ids
            ):
                candidates.discard(change.target_id)
        if not candidates:
            return set()

        # A value that differs between the periods jumps at the start of the
        #  main period. Where that matters, the result would depend on how
        #  the tool applies the main-period value: initial assignments are
        #  evaluated once, with the values of the first period (tools may
        #  implement initial assignments of parameters as functions of the
        #  parameters they read); event triggers may change; a jump of a
        #  compartment size conserves the amounts of its species.
        differing = set()
        for experiment in problem.experiments:
            preeq_values, main_values = self._kept_period_values(
                experiment, candidates
            )
            if preeq_values is None or main_values is None:
                continue
            differing |= {
                target_id
                for target_id in main_values
                if not self._values_equal(
                    preeq_values.get(target_id), main_values[target_id]
                )
            }
        if differing:
            # Initial assignments of other entities don't need to be followed:
            #  all symbols they read are already included.
            jump_sensitive = {
                entity_id
                for element in (
                    *model.getListOfInitialAssignments(),
                    *(
                        event.getTrigger()
                        for event in model.getListOfEvents()
                        if event.isSetTrigger()
                    ),
                )
                for entity_id in self._get_element_dependencies(element)
            }
            # sizes of compartments with concentration-based species, as far
            #  as determined by assignment or algebraic rules
            jump_sensitive |= {
                species.getCompartment()
                for species in model.getListOfSpecies()
                if not species.getHasOnlySubstanceUnits()
            }
            # arguments of `delay`, which would return pre-jump values after
            #  the jump
            jump_sensitive |= {
                entity_id
                for element in model.getListOfAllElements()
                if hasattr(element, "isSetMath")
                and element.isSetMath()
                and _contains_ast_type(
                    element.getMath(), libsbml.AST_FUNCTION_DELAY
                )
                for delay_ in _csymbol_function_calls(
                    sbml_math_to_sympy(element), Delay
                )
                for entity_id in self._get_math_dependencies(
                    delay_,
                    local_ids=_local_parameter_ids(element)
                    if isinstance(element, libsbml.KineticLaw)
                    else frozenset(),
                )
            }
            candidates -= differing & self._get_dependencies(jump_sensitive)

        # Values of changes encoded in the model must not depend on how the
        #  tool applies the kept changes. A single pass is sufficient: the
        #  values of the candidates' changes only depend on parameters of
        #  the parameter table, which are never candidates, so encoding a
        #  candidate doesn't make further candidates referenced.
        kept = candidates | self._condition_parameters
        referenced = self._get_dependencies(
            {
                str(symbol)
                for _, _, change in changes
                if change.target_id not in kept
                for symbol in change.target_value.free_symbols
            }
        )
        return candidates - referenced

    def _convert_experiment(
        self,
        experiment: Experiment,
        period0_assignments: dict[str, list[tuple[str, sp.Basic]]],
    ) -> None:
        """
        Convert a single experiment to SBML events or initial assignments.

        :param experiment: The experiment to convert.
        :param period0_assignments: The changes of the first period are not
            applied directly, but are added to this dictionary
            (``target_id -> [(experiment_indicator, target_value), ...]``).
            They are combined across experiments into a single initial
            assignment per target by :meth:`_create_initial_assignments`.
        """
        model = self._model
        experiment.sort_periods()
        has_preequilibration = experiment.has_preequilibration

        exp_ind_id = self.get_experiment_indicator(experiment.id)
        if model.getElementBySId(exp_ind_id) is not None:
            raise ValueError(
                f"The model has entity with ID `{exp_ind_id}`. "
                "IDs starting with `petab_` are reserved for "
                f"{self.__class__.__name__} and should not be used in the "
                "model."
            )
        # the changes of the kept periods: the experiment indicator, added
        #  to the model only once a change is encoded there, and the changes
        #  of condition parameters
        kept_changes: list[Change] = []
        indicator_change: list[Change] = []

        def use_indicator() -> str:
            if not indicator_change:
                add_sbml_parameter(
                    model, id_=exp_ind_id, constant=False, value=0
                )
                indicator_change.append(
                    Change(target_id=exp_ind_id, target_value=1)
                )
            return exp_ind_id

        kept_periods: list[ExperimentPeriod] = []

        for i_period, period in enumerate(experiment.sorted_periods):
            if period.is_preequilibration:
                # pre-equilibration cannot be represented in SBML,
                #  so we need to keep this period in the Problem.
                kept_periods.append(period)
            elif i_period == int(has_preequilibration):
                # we always keep the first non-pre-equilibration period
                #  to set the indicator parameters
                kept_periods.append(period)
            elif not period.condition_ids:
                # no condition, no changes, no need for an event,
                #  no need to keep the period unless it's the pre-equilibration
                #  or the only non-equilibration period (handled above)
                continue

            # Skip if condition ids are set by array data
            if self._is_array_data_period(period):
                continue

            # Encode the period changes in the SBML model as events
            #  that trigger at the start of the period or,
            #  for the first period, as initial assignments.
            #  Initial assignments are required for the first period,
            #  because other initial assignments may depend on
            #  the changed values.
            #  Additionally, tools that don't support events can still handle
            #  single-period experiments.
            #  Changes of condition parameters are kept as conditions
            #  instead (see the class docstring), and so are the changes of
            #  the targets selected by `keep_target`, which are added below.
            changes = [
                change
                for change in self._get_changes_for_period(period)
                if change.target_id not in self._kept_targets
            ]
            if i_period == 0:
                for change in changes:
                    if change.target_id in self._condition_parameters:
                        kept_changes.append(
                            Change(
                                target_id=self._condition_target(
                                    change.target_id
                                ),
                                target_value=change.target_value,
                            )
                        )
                        continue
                    period0_assignments.setdefault(
                        change.target_id, []
                    ).append(
                        (
                            use_indicator(),
                            _petab_to_sbml_math(change.target_value),
                        )
                    )
            elif changes:
                use_indicator()
                ev = self._create_period_start_event(
                    experiment=experiment,
                    i_period=i_period,
                    period=period,
                )
                self._create_event_assignments_for_period(ev, changes)

        if len(kept_periods) > 2:
            raise AssertionError("Expected at most two periods to be kept.")

        # The effective values of the targets selected by `keep_target`:
        #  values that are equal in both kept periods go to the condition
        #  that both periods share, others to period-specific conditions.
        preeq_values, main_values = (
            self._kept_period_values(experiment, self._kept_targets)
            if self._kept_targets
            else (None, None)
        )
        preeq_changes: list[Change] = []
        main_changes: list[Change] = []
        if preeq_values is None or main_values is None:
            values = main_values if preeq_values is None else preeq_values
            kept_changes.extend(
                Change(target_id=target_id, target_value=values[target_id])
                for target_id in sorted(values or {})
            )
        else:
            for target_id in sorted(main_values):
                preeq_value = preeq_values.get(target_id)
                main_value = main_values[target_id]
                if self._values_equal(preeq_value, main_value):
                    kept_changes.append(
                        Change(target_id=target_id, target_value=main_value)
                    )
                    continue
                if preeq_value is not None:
                    preeq_changes.append(
                        Change(target_id=target_id, target_value=preeq_value)
                    )
                main_changes.append(
                    Change(target_id=target_id, target_value=main_value)
                )

        # add conditions that set the indicator parameters, the condition
        #  parameters and the targets selected by `keep_target`
        changes = self._experiment_changes[experiment.id] = (
            indicator_change + kept_changes
        )
        experiment_condition_ids = (
            [self._get_experiment_indicator_condition_id(experiment.id)]
            if changes
            else []
        )
        for period in kept_periods:
            period.condition_ids = [
                *experiment_condition_ids,
                self.CONDITION_ID_PREEQ_ON
                if period.is_preequilibration
                else self.CONDITION_ID_PREEQ_OFF,
            ]
            if specific_changes := (
                preeq_changes if period.is_preequilibration else main_changes
            ):
                condition_id = self._get_period_condition_id(
                    experiment.id, period.is_preequilibration
                )
                self._period_changes[condition_id] = specific_changes
                period.condition_ids.append(condition_id)

        experiment.periods = kept_periods

    def _create_initial_assignments(
        self, period0_assignments: dict[str, list[tuple[str, sp.Basic]]]
    ) -> None:
        """Create initial assignments for the first period of all experiments.

        Unlike events, we can't have different initial assignments for
        different experiments, so all changes of a target are combined into
        a single piecewise expression, conditioned on the experiment
        indicators.

        :param period0_assignments: The changes of the first period of all
            experiments
            (``target_id -> [(experiment_indicator, target_value), ...]``).
        """
        model = self._model
        free_symbols_in_assignments = set()
        for target_id, changes in period0_assignments.items():
            # The initial value might only be changed for a subset of
            #  experiments. We need to keep the original initial value
            #  for all other experiments.

            # Is there an initial assignment for this target already?
            # If not, fall back to the initial value of the target.
            if (
                ia := model.getInitialAssignmentBySymbol(target_id)
            ) is not None:
                default = sbml_math_to_sympy(ia.getMath())
            else:
                # use the initial value of the target as default
                target = model.getElementBySId(target_id)
                default = self._initial_value_from_element(target)

            # Only create the initial assignment if there is
            #  actually something to change.
            if expr_cond_pairs := [
                (target_value, petab_symbol(exp_ind) > 0.5)
                for exp_ind, target_value in changes
                if target_value != default
            ]:
                expr = sp.Piecewise(
                    *expr_cond_pairs,
                    (default, True),
                )

                set_initial_assignment(model, target_id, expr)
                free_symbols_in_assignments |= expr.free_symbols

        # the target value may depend on parameters that are only
        #  introduced in the PEtab parameter table - those need
        #  to be added to the model
        for sym in free_symbols_in_assignments:
            if (
                not isinstance(sym, CSymbol)
                and model.getElementBySId(sym.name) is None
            ):
                add_sbml_parameter(model, id_=sym.name, constant=True, value=0)

    @staticmethod
    def _initial_value_from_element(target: libsbml.SBase) -> sp.Basic:
        """Get the initial value of an SBML element.

        The value of the size attribute of compartments,
        the initial concentration or amount of species (amount for
        `hasOnlySubstanceUnits=true`, concentration otherwise), and
        the value of parameters, not considering any initial assignment
        constructs.
        """
        if target is None:
            raise ValueError("`target` is None.")

        if target.getTypeCode() == libsbml.SBML_COMPARTMENT:
            return sp.Float(target.getSize())

        if target.getTypeCode() == libsbml.SBML_SPECIES:
            size = petab_symbol(target.getCompartment())
            if target.getHasOnlySubstanceUnits():
                # amount-based -> return amount
                if target.isSetInitialAmount():
                    return sp.Float(target.getInitialAmount())
                return sp.Float(target.getInitialConcentration()) * size
            # concentration-based -> return concentration
            if target.isSetInitialConcentration():
                return sp.Float(target.getInitialConcentration())

            return sp.Float(target.getInitialAmount()) / size

        if target.getTypeCode() == libsbml.SBML_PARAMETER:
            return sp.Float(target.getValue())

        raise NotImplementedError(
            "Cannot create initial assignment for unsupported SBML "
            f"entity type {target.getTypeCode()}."
        )

    def _create_period_start_event(
        self, experiment: Experiment, i_period: int, period: ExperimentPeriod
    ) -> libsbml.Event:
        """Create an event that triggers at the start of a period."""

        # TODO: for now, add separate events for each experiment x period,
        #  this could be optimized to reuse events

        ev = self._model.createEvent()
        check(ev.setId(f"_petab_event_{experiment.id}_{i_period}"))
        check(ev.setUseValuesFromTriggerTime(True))
        trigger = ev.createTrigger()
        check(trigger.setInitialValue(False))  # may trigger at t=0
        check(trigger.setPersistent(True))
        if self._petab_event_priority is not None:
            priority = ev.createPriority()
            set_math(priority, self._petab_event_priority)

        exp_ind_id = self.get_experiment_indicator(experiment.id)

        # Create trigger expressions
        # Since handling of == and !=, and distinguishing < and <=
        # (and > and >=), is a bit tricky in terms of root-finding,
        # we use these slightly more convoluted expressions.
        # (assuming that the indicator parameters are {0, 1})
        if period.is_preequilibration:
            trig_math = libsbml.parseL3Formula(
                f"({exp_ind_id} > 0.5) && ({self._preeq_indicator} > 0.5)"
            )
        else:
            trig_math = libsbml.parseL3Formula(
                f"({exp_ind_id} > 0.5) "
                f"&& ({self._preeq_indicator} < 0.5) "
                f"&& (time >= {period.time})"
            )
        check(trigger.setMath(trig_math))

        return ev

    def _add_preequilibration_indicator(
        self,
    ) -> None:
        """Add an indicator parameter for the pre-equilibration to the SBML
        model."""
        par_id = self._preeq_indicator
        if self._model.getElementBySId(par_id) is not None:
            raise ValueError(
                f"Entity with ID {par_id} already exists in the SBML model."
            )

        # add the pre-steady-state indicator parameter
        add_sbml_parameter(self._model, id_=par_id, value=0, constant=False)

    @staticmethod
    def get_experiment_indicator(experiment_id: str) -> str:
        """The ID of the experiment indicator parameter.

        The experiment indicator parameter is used to identify the
        experiment in the SBML model. It is a parameter that is set
        to 1 for the current experiment and 0 for all other
        experiments. The parameter is used in the event trigger
        to determine whether the event should be triggered.

        :param experiment_id: The ID of the experiment for which to create
            the experiment indicator parameter ID.
        """
        return f"_petab_experiment_indicator_{experiment_id}"

    @staticmethod
    def _create_event_assignments_for_period(
        event: libsbml.Event, changes: list[Change]
    ) -> None:
        """Create event assignments for a given period.

        Converts PEtab ``Change``s to equivalent SBML event assignments.

        Note that the SBML event assignment formula is not necessarily the same
        as the `targetValue` in PEtab.
        In SBML, concentrations are treated as derived quantities.
        Therefore, changing the size of a compartment will update the
        concentrations of all contained concentration-based species.
        In PEtab, such a change would not automatically update the species
        concentrations, but only the compartment size.

        Therefore, to correctly implement a PEtab change of a compartment size
        in SBML, we need to compensate for the automatic update of species
        concentrations by adding event assignments for all contained
        concentration-based species, except for assignment rule targets.

        :param event: The SBML event to which the assignments should be added.
        :param changes: The PEtab condition changes that are to be applied
            at the start of the period.
        """
        _add_assignment = ExperimentsToSbmlConverter._add_assignment
        sbml_model = event.getModel()
        assignment_rule_targets = {
            rule.getVariable()
            for rule in sbml_model.getListOfRules()
            if rule.isAssignment()
        }

        def needs_volume_compensation(species: libsbml.Species) -> bool:
            """Whether the event must keep the species' concentration
            when its compartment is resized."""
            return (
                not species.getHasOnlySubstanceUnits()
                and species.getId() not in assignment_rule_targets
            )

        # collect IDs of compartments that are changed in this period
        changed_compartments = {
            change.target_id
            for change in changes
            if sbml_model.getElementBySId(change.target_id) is not None
            and sbml_model.getElementBySId(change.target_id).getTypeCode()
            == libsbml.SBML_COMPARTMENT
        }

        for change in changes:
            sbml_target = sbml_model.getElementBySId(change.target_id)

            if sbml_target is None:
                raise ValueError(
                    f"Cannot create event assignment for change of "
                    f"`{change.target_id}`: No such entity in the SBML model."
                )

            target_type = sbml_target.getTypeCode()
            if target_type == libsbml.SBML_COMPARTMENT:
                # handle the actual compartment size change
                _add_assignment(event, change.target_id, change.target_value)

                # Changing a compartment size affects all contained
                #  concentration-based species - we need to add event
                #  assignments for those to compensate for the automatic
                #  update of their concentrations.
                # The event assignment will set the concentration to
                #   new_conc = assigned_amount / new_volume
                #            = assigned_conc * old_volume / new_volume
                #   <=> assigned_conc = new_conc * new_volume / old_volume
                # Therefore, the event assignment is not just `new_conc`,
                #  but `new_conc * new_volume / old_volume`.

                # concentration-based species in the changed compartment
                conc_species = [
                    species.getId()
                    for species in sbml_model.getListOfSpecies()
                    if species.getCompartment() == change.target_id
                    and needs_volume_compensation(species)
                ]
                for species_id in conc_species:
                    if species_change := next(
                        (c for c in changes if c.target_id == species_id), None
                    ):
                        # there is an explicit change for this species
                        #  in this period
                        new_conc = species_change.target_value
                    else:
                        # no explicit change, use the pre-event concentration
                        new_conc = petab_symbol(species_id)

                    _add_assignment(
                        event,
                        species_id,
                        # new_conc * new_volume / old_volume
                        new_conc
                        * change.target_value
                        / petab_symbol(change.target_id),
                    )
            elif (
                target_type != libsbml.SBML_SPECIES
                or sbml_target.getCompartment() not in changed_compartments
                or not needs_volume_compensation(sbml_target)
            ):
                # Handle any changes other than compartments and
                #  concentration-based species inside resized compartments
                #  that we already handled above.
                # Those translate directly to event assignments.
                _add_assignment(event, change.target_id, change.target_value)

    @staticmethod
    def _add_assignment(
        event: libsbml.Event, target_id: str, target_value: sp.Basic
    ) -> None:
        """Add a single event assignment to the given event
        and apply any necessary changes to the model."""
        sbml_model = event.getModel()
        target_value = _petab_to_sbml_math(target_value)
        ea = event.createEventAssignment()
        ea.setVariable(target_id)
        set_math(ea, target_value)

        # target needs const=False, and target may not exist yet
        #  (e.g., in case of output parameters added in the observable
        #  table)
        target = sbml_model.getElementBySId(target_id)
        if target is None:
            add_sbml_parameter(
                sbml_model, id_=target_id, constant=False, value=0
            )
        else:
            # We can safely change the `constant` attribute of the target.
            #  "Constant" does not imply "boundary condition" in SBML.
            target.setConstant(False)

        # the target value may depend on parameters that are only
        #  introduced in the PEtab parameter table - those need
        #  to be added to the model
        for sym in target_value.free_symbols:
            if (
                not isinstance(sym, CSymbol)
                and sbml_model.getElementBySId(sym.name) is None
            ):
                add_sbml_parameter(
                    sbml_model, id_=sym.name, constant=True, value=0
                )

    def _add_indicators_to_conditions(self) -> None:
        """After converting the experiments to events, add the indicator
        parameters for the pre-equilibration period and for the different
        experiments to the remaining conditions.
        Then remove all other conditions."""
        problem = self._new_problem

        # create conditions for indicator parameters
        problem += Condition(
            id=self.CONDITION_ID_PREEQ_ON,
            changes=[Change(target_id=self._preeq_indicator, target_value=1)],
        )

        problem += Condition(
            id=self.CONDITION_ID_PREEQ_OFF,
            changes=[Change(target_id=self._preeq_indicator, target_value=0)],
        )

        # add conditions for the experiment indicators and the condition
        #  parameters
        for experiment in problem.experiments:
            if changes := self._experiment_changes.get(experiment.id):
                problem += Condition(
                    id=self._get_experiment_indicator_condition_id(
                        experiment.id
                    ),
                    changes=changes,
                )
        for condition_id, changes in self._period_changes.items():
            problem += Condition(id=condition_id, changes=changes)

        #  All other changes have been encoded in event assignments or
        #  initial assignments and can be removed. Only keep the conditions
        #  setting our indicators and the condition parameters.
        problem.condition_tables = [
            ConditionTable(
                [
                    condition
                    for condition in problem.conditions
                    if condition.id.startswith("_petab")
                ]
            )
        ]
