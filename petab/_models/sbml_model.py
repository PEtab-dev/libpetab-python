"""Functions for handling SBML models"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import libsbml
import sympy as sp
from sbmlmath import sbml_math_to_sympy

from .._utils import _generate_path
from ..v1.sbml import (
    get_sbml_model,
    load_sbml_from_string,
    write_sbml,
)
from . import MODEL_TYPE_SBML
from ._entities import EntityCategory, EntityDynamics, EntityInfo
from .model import Model

__all__ = ["SbmlModel"]

logger = logging.getLogger(__name__)

#: libSBML severities of warnings. Infos are ignored, any other severity is
#: treated as an error.
_SBML_WARNINGS = {
    libsbml.LIBSBML_SEV_WARNING,
    libsbml.LIBSBML_SEV_GENERAL_WARNING,
}


class _SbmlIssue(NamedTuple):
    """An error or warning reported by libSBML."""

    severity: int
    #: Severity and category, e.g., "Error (MathML consistency)".
    kind: str
    message: str
    #: The line in the SBML text. Differs between the original and the
    #: re-serialized text, e.g., after copying the model.
    line: int

    def __str__(self):
        return f"libSBML {self.kind}, line {self.line}: {self.message}"

    def same_issue(self, other: _SbmlIssue) -> bool:
        """Check whether both describe the same issue, ignoring the line."""
        return self[:3] == other[:3]


def _get_error_log_issues(document: libsbml.SBMLDocument) -> list[_SbmlIssue]:
    """Get the errors and warnings in the error log of an SBML document."""
    issues = []
    for i in range(document.getNumErrors()):
        error = document.getError(i)
        if (severity := error.getSeverity()) == libsbml.LIBSBML_SEV_INFO:
            continue
        issues.append(
            _SbmlIssue(
                severity=severity,
                kind=f"{error.getSeverityAsString()} "
                f"({error.getCategoryAsString()})",
                message=error.getMessage().strip(),
                line=error.getLine(),
            )
        )
    return issues


class SbmlModel(Model):
    """PEtab wrapper for SBML models"""

    type_id = MODEL_TYPE_SBML

    def __init__(
        self,
        sbml_model: libsbml.Model = None,
        sbml_reader: libsbml.SBMLReader = None,
        sbml_document: libsbml.SBMLDocument = None,
        model_id: str | None = None,
        rel_path: Path | str | None = None,
        base_path: str | Path | None = None,
    ):
        """Constructor.

        :param sbml_model: SBML model. Optional if `sbml_document` is given.
        :param sbml_reader: SBML reader. Optional.
        :param sbml_document: SBML document. Optional if `sbml_model` is given.
        :param model_id: Model ID. Defaults to the SBML model ID."""
        super().__init__()

        self.rel_path = rel_path
        self.base_path = base_path

        if sbml_model is None and sbml_document is None:
            raise ValueError(
                "Either sbml_model or sbml_document must be given."
            )

        if sbml_model is None:
            sbml_model = sbml_document.getModel()

        if sbml_document is None:
            sbml_document = sbml_model.getSBMLDocument()

        self.sbml_reader: libsbml.SBMLReader | None = sbml_reader
        self.sbml_document: libsbml.SBMLDocument | None = sbml_document
        self.sbml_model: libsbml.Model | None = sbml_model

        self._model_id = model_id or sbml_model.getIdAttribute()
        # The SBML document, and the issues in its error log, e.g., from
        #  parsing the SBML file. libSBML's consistency checks would change
        #  the log.
        document = (
            sbml_model.getSBMLDocument()
            if sbml_model is not None
            else sbml_document
        )
        self._initial_issues: (
            tuple[libsbml.SBMLDocument | None, list[_SbmlIssue]] | None
        ) = (
            (document, _get_error_log_issues(document))
            if document is not None
            else None
        )

    def __getstate__(self):
        """Return state for pickling"""
        state = self.__dict__.copy()

        # libsbml stuff cannot be serialized directly
        if self.sbml_model:
            state["sbml_string"] = self.to_sbml_str()

        exclude = ["sbml_reader", "sbml_document", "sbml_model"]
        for key in exclude:
            state.pop(key)
        state["_initial_issues"] = self._get_initial_issues()

        return state

    def __setstate__(self, state):
        """Set state after unpickling"""
        # load SBML model from pickled string
        sbml_string = state.pop("sbml_string", None)
        if sbml_string:
            (
                self.sbml_reader,
                self.sbml_document,
                self.sbml_model,
            ) = load_sbml_from_string(sbml_string)
        else:
            self.sbml_reader = self.sbml_document = self.sbml_model = None

        initial_issues = state.pop("_initial_issues")
        self.__dict__.update(state)
        self._initial_issues = (self.sbml_document, initial_issues)

    @staticmethod
    def from_file(
        filepath_or_buffer,
        model_id: str | None = None,
        base_path: str | Path | None = None,
    ) -> SbmlModel:
        sbml_reader, sbml_document, sbml_model = get_sbml_model(
            _generate_path(filepath_or_buffer, base_path=base_path)
        )
        return SbmlModel(
            sbml_model=sbml_model,
            sbml_reader=sbml_reader,
            sbml_document=sbml_document,
            model_id=model_id,
            rel_path=filepath_or_buffer,
            base_path=base_path,
        )

    @staticmethod
    def from_string(sbml_string, model_id: str | None = None) -> SbmlModel:
        """Create SBML model from an SBML string.

        :param sbml_string: SBML model as string.
        :param model_id: Model ID. Defaults to the SBML model ID.
        """
        sbml_reader, sbml_document, sbml_model = load_sbml_from_string(
            sbml_string
        )

        if not model_id:
            model_id = sbml_model.getIdAttribute()

        return SbmlModel(
            sbml_model=sbml_model,
            sbml_reader=sbml_reader,
            sbml_document=sbml_document,
            model_id=model_id,
        )

    @staticmethod
    def from_antimony(ant_model: str | Path, **kwargs) -> SbmlModel:
        """Create SBML model from an Antimony model.

        Requires the `antimony` package (https://github.com/sys-bio/antimony).

        :param ant_model: Antimony model as string or path to file.
            Strings are interpreted as Antimony model strings.
        :param kwargs: Additional keyword arguments passed to
            :meth:`SbmlModel.from_string`.
        """
        sbml_str = antimony2sbml(ant_model)
        return SbmlModel.from_string(sbml_str, **kwargs)

    def to_antimony(self) -> str:
        """Convert the SBML model to an Antimony string."""
        import antimony as ant

        sbml_str = self.to_sbml_str()

        ant.clearPreviousLoads()
        ant.freeAll()

        if ant.loadSBMLString(sbml_str) < 0:
            raise RuntimeError(ant.getLastError())

        return ant.getAntimonyString()

    def to_sbml_str(self) -> str:
        """Convert the SBML model to an SBML/XML string."""
        sbml_document = self.sbml_model.getSBMLDocument()
        sbml_writer = libsbml.SBMLWriter()
        return sbml_writer.writeSBMLToString(sbml_document)

    @property
    def model_id(self):
        return self._model_id

    @model_id.setter
    def model_id(self, model_id):
        self._model_id = model_id

    def to_file(self, filename: str | Path | None = None) -> None:
        write_sbml(
            self.sbml_document or self.sbml_model.getSBMLDocument(),
            filename or _generate_path(self.rel_path, self.base_path),
        )

    def get_parameter_value(self, id_: str) -> float:
        parameter = self.sbml_model.getParameter(id_)
        if not parameter:
            raise ValueError(f"Parameter {id_} does not exist.")
        return parameter.getValue()

    def get_free_parameter_ids_with_values(
        self,
    ) -> Iterable[tuple[str, float]]:
        rule_targets = {
            ar.getVariable() for ar in self.sbml_model.getListOfRules()
        }

        def get_initial(p):
            # return the initial assignment value if there is one, and it is a
            # number; `None`, if there is a non-numeric initial assignment;
            # otherwise, the parameter value
            if ia := self.sbml_model.getInitialAssignmentBySymbol(p.getId()):
                sym_expr = sympify_sbml(ia.getMath())
                return (
                    float(sym_expr.evalf())
                    if sym_expr.evalf().is_Number
                    else None
                )
            return p.getValue()

        return (
            (p.getId(), initial)
            for p in self.sbml_model.getListOfParameters()
            if p.getId() not in rule_targets
            and (initial := get_initial(p)) is not None
        )

    def get_parameter_ids(self) -> Iterable[str]:
        rule_targets = {
            ar.getVariable() for ar in self.sbml_model.getListOfRules()
        }

        return (
            p.getId()
            for p in self.sbml_model.getListOfParameters()
            if p.getId() not in rule_targets
        )

    def get_parameter_ids_with_values(self) -> Iterable[tuple[str, float]]:
        rule_targets = {
            ar.getVariable() for ar in self.sbml_model.getListOfRules()
        }

        return (
            (p.getId(), p.getValue())
            for p in self.sbml_model.getListOfParameters()
            if p.getId() not in rule_targets
        )

    def _get_initial_assignment_values(self) -> dict[str, float | None]:
        """Get the targets of all initial assignments and their values.

        The value is the result of evaluating the assignment if it is
        closed-form (see :func:`_evaluate_closed_math`), otherwise ``None``.
        """
        return {
            ia.getSymbol(): _evaluate_closed_math(ia.getMath())
            for ia in self.sbml_model.getListOfInitialAssignments()
            if ia.isSetMath()
        }

    def has_entity_with_id(self, entity_id) -> bool:
        return self.sbml_model.getElementBySId(entity_id) is not None

    def _get_model_entity_checker(self) -> Callable[[str], bool]:
        # `getElementBySId` scans the whole model, so it is only called for
        #  IDs that occur in the model at all
        ids = {
            element.getIdAttribute()
            for element in self.sbml_model.getListOfAllElements()
            if element.isSetIdAttribute()
        }
        return lambda id_: id_ in ids and self.has_entity_with_id(id_)

    def get_valid_parameters_for_parameter_table(self) -> Iterable[str]:
        # All parameters except rule-targets
        disallowed_set = {
            ar.getVariable() for ar in self.sbml_model.getListOfRules()
        }

        return (
            p.getId()
            for p in self.sbml_model.getListOfParameters()
            if p.getId() not in disallowed_set
        )

    def get_valid_ids_for_condition_table(self) -> Iterable[str]:
        return (
            x.getId()
            for x in itertools.chain(
                self.sbml_model.getListOfParameters(),
                self.sbml_model.getListOfSpecies(),
                self.sbml_model.getListOfCompartments(),
            )
        )

    def symbol_allowed_in_observable_formula(self, id_: str) -> bool:
        return self.sbml_model.getElementBySId(id_) or id_ == "time"

    def get_referenced_ids(self) -> set[str]:
        """Get the IDs that the model refers to.

        These are the IDs in the math of any model element (e.g., kinetic
        laws, rules, initial assignments, events), and those referred to as
        conversion factors. IDs that are only defined, but not referred to,
        are not included.
        """
        ids = set()
        for element in self.sbml_model.getListOfAllElements():
            if not (hasattr(element, "isSetMath") and element.isSetMath()):
                continue
            nodes = [element.getMath()]
            while nodes:
                node = nodes.pop()
                if node.getType() == libsbml.AST_NAME:
                    ids.add(node.getName())
                nodes += [
                    node.getChild(i) for i in range(node.getNumChildren())
                ]
        # conversion factors refer to parameters by attribute, not in math
        ids |= {
            element.getConversionFactor()
            for element in [
                self.sbml_model,
                *self.sbml_model.getListOfSpecies(),
            ]
            if element.isSetConversionFactor()
        }
        return ids

    def is_valid(self) -> bool:
        """Check whether the model is free of SBML errors.

        Uses libSBML's consistency checks, except for unit consistency, on
        the current model.
        Issues in the SBML document's error log when this object was created
        (e.g., parse errors) are also reported while that document is in
        use, even after changes to the model.
        Errors and warnings are logged.
        """
        issues = self._get_validation_issues()
        for level, message in issues:
            logger.log(level, message)
        return all(level < logging.ERROR for level, _ in issues)

    def _get_validation_issues(self) -> list[tuple[int, str]]:
        """Get libSBML's errors and warnings for the model.

        See :meth:`is_valid` and :meth:`Model._get_validation_issues`.
        The checks run on a copy of the SBML document, which does not
        modify the document, and is not affected by its error log: libSBML
        skips the checks if the error log contains errors.
        """
        if (error := self._get_read_error()) is not None:
            return [(logging.ERROR, error)]

        document = self.sbml_model.getSBMLDocument().clone()
        # `clone` does not copy the error log (libSBML 5.21), but to be sure
        document.getErrorLog().clearLog()
        document.setConsistencyChecks(
            libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, False
        )
        document.checkConsistency()
        fresh_issues = _get_error_log_issues(document)
        # e.g., if the consistency checks had run before
        issues = [
            initial
            for initial in self._get_initial_issues()
            if not any(initial.same_issue(issue) for issue in fresh_issues)
        ] + fresh_issues

        return [
            (
                logging.WARNING
                if issue.severity in _SBML_WARNINGS
                else logging.ERROR,
                str(issue),
            )
            for issue in issues
        ]

    def _get_read_error(self) -> str | None:
        """Get libSBML's errors if the SBML document contains no model.

        E.g., if the SBML text could not be parsed.
        """
        if self.sbml_model is not None:
            return None
        return "\n".join(
            str(issue)
            for issue in self._get_initial_issues()
            if issue.severity not in _SBML_WARNINGS
        ) or ("The SBML document does not contain a model.")

    def _get_initial_issues(self) -> list[_SbmlIssue]:
        """Get the issues in the current SBML document's initial error log.

        :returns: The issues. Empty if the current document is not the one
            this object was created with.
        """
        if self._initial_issues is None:
            return []
        initial_document, issues = self._initial_issues
        current_document = (
            self.sbml_model.getSBMLDocument()
            if self.sbml_model is not None
            else self.sbml_document
        )
        # `SBase.__eq__` compares the underlying objects, not the proxies
        if current_document != initial_document:
            return []
        return issues

    def is_state_variable(self, id_: str) -> bool:
        return (
            self.sbml_model.getSpecies(id_) is not None
            or self.sbml_model.getCompartment(id_) is not None
            or self.sbml_model.getRuleByVariable(id_) is not None
        )

    def _iter_entities(
        self, ids: Iterable[str] | None = None
    ) -> Iterator[EntityInfo]:
        """Iterate over the entities of the model.

        Elements are classified as follows:

        * parameters, species, compartments, and species references
          (stoichiometries): by their rules, event assignments, and
          participation in reactions;
        * reactions (their rates): algebraic quantities;
        * events, function definitions, modifier species references, rules,
          initial assignments, and event assignments: non-quantities.

        Other elements with an ID, e.g., local parameters, unit definitions,
        or elements of SBML packages, are not classified.
        Of ``comp`` models, only the main model is considered.
        Variables that are determined by algebraic rules are not detected
        as algebraic.

        See :meth:`petab._models.model.Model._iter_entities`.
        """
        ids = None if ids is None else set(ids)
        model = self.sbml_model
        rule_types = {
            rule.getVariable(): rule.getTypeCode()
            for rule in model.getListOfRules()
            if not rule.isAlgebraic()
        }
        event_assignment_targets = {
            ea.getVariable()
            for event in model.getListOfEvents()
            for ea in event.getListOfEventAssignments()
        }
        reactants_and_products = {
            species_ref.getSpecies()
            for reaction in model.getListOfReactions()
            for species_ref in itertools.chain(
                reaction.getListOfReactants(), reaction.getListOfProducts()
            )
        }
        # Not `getListOfAllElements`, which is quadratic in the model size,
        #  and which would include local parameters of SBML L2 models.
        for element in _iter_sbml_elements(model):
            if not element.isSetIdAttribute():
                continue
            id_ = element.getIdAttribute()
            if ids is not None and id_ not in ids:
                continue
            type_code = element.getTypeCode()
            rule_type = rule_types.get(id_)
            if type_code == libsbml.SBML_REACTION:
                category = EntityCategory.OTHER_QUANTITY
                dynamics = EntityDynamics.ALGEBRAIC
            elif (
                category := _SBML_VARIABLE_CATEGORIES.get(type_code)
            ) is None:
                category = EntityCategory.NON_QUANTITY
                dynamics = None
            elif rule_type == libsbml.SBML_ASSIGNMENT_RULE or (
                type_code == libsbml.SBML_SPECIES_REFERENCE
                and element.isSetStoichiometryMath()
            ):
                dynamics = EntityDynamics.ALGEBRAIC
            elif rule_type == libsbml.SBML_RATE_RULE or (
                type_code == libsbml.SBML_SPECIES
                and not element.getBoundaryCondition()
                and not element.getConstant()
                and id_ in reactants_and_products
            ):
                dynamics = EntityDynamics.DIFFERENTIAL
            else:
                dynamics = EntityDynamics.CONSTANT
            yield EntityInfo(
                id=id_,
                category=category,
                dynamics=dynamics,
                event_assigned=id_ in event_assignment_targets,
                native_type=f"sbml:{type(element).__name__}",
            )


#: Categories of SBML elements whose value can be set or computed,
#: by type code.
_SBML_VARIABLE_CATEGORIES = {
    libsbml.SBML_PARAMETER: EntityCategory.PARAMETER,
    libsbml.SBML_SPECIES: EntityCategory.SPECIES,
    libsbml.SBML_COMPARTMENT: EntityCategory.COMPARTMENT,
    libsbml.SBML_SPECIES_REFERENCE: EntityCategory.OTHER_QUANTITY,
}


def _iter_sbml_elements(model: libsbml.Model) -> Iterator[libsbml.SBase]:
    """Iterate over the SBML core elements of a model that may have an ID.

    Local parameters are not included.
    """
    yield from model.getListOfFunctionDefinitions()
    yield from model.getListOfCompartments()
    yield from model.getListOfSpecies()
    yield from model.getListOfParameters()
    for reaction in model.getListOfReactions():
        yield reaction
        yield from reaction.getListOfReactants()
        yield from reaction.getListOfProducts()
        yield from reaction.getListOfModifiers()
    yield from model.getListOfEvents()
    # Before SBML L3V2, the following elements cannot have IDs.
    if (model.getLevel(), model.getVersion()) < (3, 2):
        return
    yield from model.getListOfRules()
    yield from model.getListOfInitialAssignments()
    for event in model.getListOfEvents():
        yield from event.getListOfEventAssignments()


# AST node types that refer to model entities, function definitions, or time
_AST_NON_CLOSED_TYPES = {
    libsbml.AST_NAME,
    libsbml.AST_NAME_TIME,
    libsbml.AST_FUNCTION,
    libsbml.AST_FUNCTION_DELAY,
    libsbml.AST_FUNCTION_RATE_OF,
}


def _evaluate_closed_math(math_: libsbml.ASTNode) -> float | None:
    """Evaluate a closed-form SBML math expression.

    An expression is closed-form if it refers to no model entities, function
    definitions, or time, and evaluates to a real number or infinity. The
    first part is decided syntactically: ``a - a`` is not closed-form.

    :returns: The value of the expression, or ``None`` if it is not
        closed-form.

    >>> from libsbml import parseL3Formula
    >>> _evaluate_closed_math(parseL3Formula("2 * 3"))
    6.0
    >>> _evaluate_closed_math(parseL3Formula("log(2, 8)"))
    3.0
    >>> print(_evaluate_closed_math(parseL3Formula("a - a")))
    None
    >>> print(_evaluate_closed_math(parseL3Formula("time")))
    None
    >>> print(_evaluate_closed_math(parseL3Formula("sqrt(-1)")))
    None
    """
    nodes = [math_]
    while nodes:
        node = nodes.pop()
        if node.getType() in _AST_NON_CLOSED_TYPES:
            return None
        nodes.extend(node.getChild(i) for i in range(node.getNumChildren()))

    try:
        expr = sympify_sbml(math_)
    except ValueError:
        # e.g., inconsistent units
        return None
    # numbers with units are converted to `pint.Quantity`
    expr = getattr(expr, "magnitude", expr)
    try:
        value = expr.evalf() if isinstance(expr, sp.Expr) else None
    except (TypeError, ValueError, ArithmeticError):
        # e.g., some piecewise expressions, `rem(1, 0)`, `log(1, 2)`
        return None
    if value is None or not value.is_Number or value is sp.nan:
        # booleans, complex numbers, complex infinity, NaN
        return None
    return float(value)


def sympify_sbml(sbml_obj: libsbml.ASTNode | libsbml.SBase) -> sp.Expr:
    """Convert SBML math expression to sympy expression.

    Parameters
    ----------
    sbml_obj:
        SBML math element or an SBML object with a math element.

    Returns
    -------
    The sympy expression corresponding to ``sbml_obj``.
    """
    return sbml_math_to_sympy(sbml_obj)


def antimony2sbml(ant_model: str | Path) -> str:
    """Convert Antimony model to SBML.

    :param ant_model: Antimony model as string or path to file.
        Strings are interpreted as Antimony model strings.

    :returns:
        The SBML model as string.
    """
    import antimony as ant

    # Unload everything / free memory
    ant.clearPreviousLoads()
    ant.freeAll()

    try:
        # potentially fails because of too long file name
        is_file = ant_model and Path(ant_model).exists()
    except OSError:
        is_file = False

    if is_file:
        status = ant.loadAntimonyFile(str(ant_model))
    else:
        status = ant.loadAntimonyString(ant_model)
    if status < 0:
        raise RuntimeError(
            f"Antimony model could not be loaded: {ant.getLastError()}"
        )

    if (main_module_name := ant.getMainModuleName()) is None:
        raise AssertionError("There is no Antimony module.")

    sbml_str = ant.getSBMLString(main_module_name)
    if not sbml_str:
        raise ValueError("Antimony model could not be converted to SBML.")

    return sbml_str
