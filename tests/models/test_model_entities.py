"""Tests for the classification of model entities."""

import libsbml
import pytest

from petab._models._entities import (
    EntityCategory,
    EntityDynamics,
    EntityInfo,
)
from petab.v2.models.sbml_model import SbmlModel


def assert_consistent(model):
    """`_iter_entities` with and without IDs, and `_get_entity` agree."""
    entities = list(model._iter_entities())
    assert len({e.id for e in entities}) == len(entities)
    for info in entities:
        assert model._get_entity(info.id) == info
    return {e.id: e for e in entities}


@pytest.fixture
def sbml_model() -> SbmlModel:
    return SbmlModel.from_antimony("""
        function f(x)
          2 * x
        end

        model m
        compartment c = 2
        species S in c = 1
        species B in c
        $B = 3
        species B_ev in c
        $B_ev = 3
        species B_rate in c
        $B_rate = 3
        species S_ar in c
        species S_const in c
        const S_const = 5
        species S_free in c
        S_free = 4

        J0: S -> ; k * S

        k = 0.1
        k_ev = 1
        k_ar := 2 * k
        S_ar := 2 * k
        k_rate' = 1
        k_rate = 0
        B_rate' = 1
        k_ia = 2 * k

        E1: at time > 1: k_ev = 2, B_ev = 1
        end
    """)


@pytest.mark.parametrize(
    "id_, category, dynamics, event_assigned",
    [
        ("k", EntityCategory.PARAMETER, EntityDynamics.CONSTANT, False),
        ("k_ev", EntityCategory.PARAMETER, EntityDynamics.CONSTANT, True),
        ("k_ar", EntityCategory.PARAMETER, EntityDynamics.ALGEBRAIC, False),
        (
            "k_rate",
            EntityCategory.PARAMETER,
            EntityDynamics.DIFFERENTIAL,
            False,
        ),
        ("k_ia", EntityCategory.PARAMETER, EntityDynamics.CONSTANT, False),
        ("S", EntityCategory.SPECIES, EntityDynamics.DIFFERENTIAL, False),
        # boundary species
        ("B", EntityCategory.SPECIES, EntityDynamics.CONSTANT, False),
        ("B_ev", EntityCategory.SPECIES, EntityDynamics.CONSTANT, True),
        ("B_rate", EntityCategory.SPECIES, EntityDynamics.DIFFERENTIAL, False),
        ("S_ar", EntityCategory.SPECIES, EntityDynamics.ALGEBRAIC, False),
        ("S_const", EntityCategory.SPECIES, EntityDynamics.CONSTANT, False),
        # in no reaction, no rule
        ("S_free", EntityCategory.SPECIES, EntityDynamics.CONSTANT, False),
        ("c", EntityCategory.COMPARTMENT, EntityDynamics.CONSTANT, False),
        ("J0", EntityCategory.OTHER_QUANTITY, EntityDynamics.ALGEBRAIC, False),
        ("E1", EntityCategory.NON_QUANTITY, None, False),
        ("f", EntityCategory.NON_QUANTITY, None, False),
    ],
)
def test_sbml_entities(sbml_model, id_, category, dynamics, event_assigned):
    element = sbml_model.sbml_model.getElementBySId(id_)
    assert sbml_model._get_entity(id_) == EntityInfo(
        id=id_,
        category=category,
        dynamics=dynamics,
        event_assigned=event_assigned,
        native_type=f"sbml:{type(element).__name__}",
    )


def test_sbml_iter_entities(sbml_model):
    entities = assert_consistent(sbml_model)
    # elements without ID, e.g., species references of `J0`, are not
    #  included
    assert entities.keys() == {
        "f",
        "c",
        "S",
        "B",
        "B_ev",
        "B_rate",
        "S_ar",
        "S_const",
        "S_free",
        "J0",
        "k",
        "k_ev",
        "k_ar",
        "k_rate",
        "k_ia",
        "E1",
    }
    assert sbml_model._get_entity("nonexistent") is None
    assert {
        e.id for e in sbml_model._iter_entities(["k", "S", "nonexistent"])
    } == {"k", "S"}


def test_sbml_live_mutation(sbml_model):
    assert sbml_model._get_entity("k").dynamics == EntityDynamics.CONSTANT
    rule = sbml_model.sbml_model.createAssignmentRule()
    rule.setVariable("k")
    rule.setMath(libsbml.parseL3Formula("1"))
    assert sbml_model._get_entity("k").dynamics == EntityDynamics.ALGEBRAIC


def test_sbml_ids_of_rules_and_assignments():
    """IDs of rules, initial assignments, and event assignments are
    non-quantity entities."""
    model = SbmlModel.from_antimony("""
        a = 1
        b := 2 * a
        c = 2 * a
        at time > 1: a = 2
    """)
    sbml_model = model.sbml_model
    sbml_model.getRuleByVariable("b").setIdAttribute("rule1")
    sbml_model.getInitialAssignmentBySymbol("c").setIdAttribute("ia1")
    sbml_model.getEvent(0).getEventAssignment(0).setIdAttribute("ea1")
    entities = assert_consistent(model)
    for id_, native_type in (
        ("rule1", "sbml:AssignmentRule"),
        ("ia1", "sbml:InitialAssignment"),
        ("ea1", "sbml:EventAssignment"),
    ):
        assert entities[id_] == EntityInfo(
            id=id_,
            category=EntityCategory.NON_QUANTITY,
            dynamics=None,
            native_type=native_type,
        )


def test_sbml_ids_of_rules_before_l3v2():
    """Before SBML L3V2, rules cannot have IDs; none are reported."""
    model = SbmlModel.from_antimony("""
        a = 1
        b := 2 * a
    """)
    assert model.sbml_model.getSBMLDocument().setLevelAndVersion(3, 1)
    # libsbml accepts this in memory, but the ID would be invalid
    rule = model.sbml_model.getRule(0)
    rule.setIdAttribute("rule1")
    assert rule.isSetIdAttribute()
    assert "rule1" not in {e.id for e in model._iter_entities()}


def test_sbml_ids_of_other_elements():
    """IDs of elements that are not enumerated are not entities."""
    model = SbmlModel.from_antimony("""
        S -> ; k * S
        k = 1
        S = 1
    """)
    reaction = model.sbml_model.getReaction(0)
    reaction.getKineticLaw().setIdAttribute("kl")
    assert model.sbml_model.getElementBySId("kl") is not None
    assert model._get_entity("kl") is None
    assert "kl" not in assert_consistent(model)


def test_sbml_species_reference_and_l2_local_parameter():
    document = libsbml.SBMLDocument(2, 4)
    model = document.createModel()
    model.setId("m")
    c = model.createCompartment()
    c.setId("c")
    c.setSize(1)
    s = model.createSpecies()
    s.setId("S")
    s.setCompartment("c")
    s.setInitialConcentration(1)
    reaction = model.createReaction()
    reaction.setId("R")
    reactant = reaction.createReactant()
    reactant.setSpecies("S")
    reactant.setId("sr")
    reactant.setStoichiometry(2)
    kinetic_law = reaction.createKineticLaw()
    local = kinetic_law.createParameter()
    local.setId("k_local")
    local.setValue(1)
    kinetic_law.setMath(libsbml.parseL3Formula("k_local * S"))
    reactant2 = reaction.createReactant()
    reactant2.setSpecies("S")
    reactant2.setId("sr_math")
    reactant2.createStoichiometryMath().setMath(
        libsbml.parseL3Formula("2 * c")
    )

    sbml_model = SbmlModel(sbml_model=model)
    assert (
        sbml_model._get_entity("sr_math").dynamics == EntityDynamics.ALGEBRAIC
    )
    assert sbml_model._get_entity("sr") == EntityInfo(
        id="sr",
        category=EntityCategory.OTHER_QUANTITY,
        dynamics=EntityDynamics.CONSTANT,
        native_type="sbml:SpeciesReference",
    )
    assert sbml_model._get_entity("k_local") is None
    assert "k_local" not in assert_consistent(sbml_model)


def test_model_entity_checker():
    """The checker agrees with `has_entity_with_id`, also for IDs of SBML
    elements other than parameters, species, etc., e.g., kinetic laws."""
    model = SbmlModel.from_antimony("""
        J0: S -> ; k * S
        k = 1
        S = 1
    """)
    model.sbml_model.getReaction(0).getKineticLaw().setIdAttribute("kl")
    is_model_entity = model._get_model_entity_checker()
    for id_ in ("k", "S", "J0", "kl", "nonexistent"):
        assert is_model_entity(id_) == model.has_entity_with_id(id_)
    assert is_model_entity("kl")
    assert not is_model_entity("nonexistent")
