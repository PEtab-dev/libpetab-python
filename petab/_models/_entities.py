"""Classification of model entities.

Each model class (subclass of :class:`petab._models.model.Model`)
describes the entities of its model as :class:`EntityInfo` objects
(:meth:`petab._models.model.Model._iter_entities`).
Checks of these descriptions against the rules of a PEtab version belong
to that version's validation code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "EntityCategory",
    "EntityDynamics",
    "EntityInfo",
]


class EntityCategory(StrEnum):
    """What a model entity is."""

    #: A model parameter, e.g., an SBML parameter.
    #: Not necessarily constant; see :class:`EntityDynamics`.
    PARAMETER = "parameter"
    #: An amount or concentration of a chemical species.
    SPECIES = "species"
    #: A compartment; its value is the compartment size.
    COMPARTMENT = "compartment"
    #: Any other quantity, e.g., a reaction rate or a stoichiometry.
    OTHER_QUANTITY = "other_quantity"
    #: An identifier that does not denote a number, e.g., an event or
    #: a function definition.
    NON_QUANTITY = "non_quantity"


class EntityDynamics(StrEnum):
    """How the value of an entity evolves over time.

    This is the *entity type* defined by the PEtab v2 specification.
    For species, it refers to the amount; the concentration of a
    constant species changes with the size of its compartment.
    """

    #: Constant, or piecewise constant if subject to event assignments.
    CONSTANT = "constant"
    #: Defined by a time derivative.
    DIFFERENTIAL = "differential"
    #: Determined by an algebraic equation that is in effect throughout the
    #: simulation, e.g., the target of an SBML assignment rule, or a
    #: reaction rate.
    ALGEBRAIC = "algebraic"


@dataclass(frozen=True, kw_only=True)
class EntityInfo:
    """Description of a model entity.

    :ivar id: The entity's ID in the model.
    :ivar category: What the entity is.
    :ivar dynamics: How the entity's value evolves.
        ``None`` for :attr:`EntityCategory.NON_QUANTITY` entities.
    :ivar event_assigned: Whether the entity is the target of an event
        assignment.
    :ivar native_type: The model-specific type of the entity,
        e.g., ``"sbml:Species"``. For messages only.
    """

    id: str
    category: EntityCategory
    dynamics: EntityDynamics | None
    event_assigned: bool = False
    native_type: str = ""
