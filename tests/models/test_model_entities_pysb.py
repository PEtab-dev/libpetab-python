"""Tests for the classification of PySB model entities."""

import pysb
import pytest

from petab._models._entities import (
    EntityCategory,
    EntityDynamics,
    EntityInfo,
)
from petab.v2.models.bngl_model import _locate_bng2
from petab.v2.models.pysb_model import PySBModel

from .test_model_entities import assert_consistent


@pytest.fixture
def pysb_model(clean_pysb_exports) -> PySBModel:
    model = pysb.Model(name="m")
    A = pysb.Monomer("A", ["b", "s"], {"s": ["u", "p"]})
    B = pysb.Monomer("B", ["a"])
    C = pysb.Monomer("C", ["x", "x"], {"x": ["u", "p"]})
    c = pysb.Compartment("c", size=None)
    vol = pysb.Parameter("vol", 2)
    c2 = pysb.Compartment("c2", size=vol, parent=c, dimension=2)
    A0 = pysb.Parameter("A0", 10)
    k = pysb.Parameter("k", 1)
    pysb.Expression("e", k * 2)
    pysb.Initial(A(b=None, s="u") ** c, A0)
    pysb.Initial(B(a=None) ** c, A0, fixed=True)
    pysb.Initial(B(a=None) ** c2, A0)
    pysb.Initial(C(x=pysb.MultiState("u", "p")) ** c, A0, fixed=True)
    obs = pysb.Observable("obs", A())
    x = pysb.Tag("x")
    pysb.Expression("loc", obs(x) * 2)
    pysb.Rule(
        "r", A(b=None) ** c + B(a=None) ** c | A(b=1) ** c % B(a=1) ** c, k, k
    )
    return PySBModel(model=model, model_id="m")


@pytest.mark.parametrize(
    "id_, category, dynamics, native_type",
    [
        ("k", EntityCategory.PARAMETER, EntityDynamics.CONSTANT, "Parameter"),
        (
            "vol",
            EntityCategory.PARAMETER,
            EntityDynamics.CONSTANT,
            "Parameter",
        ),
        (
            "e",
            EntityCategory.OTHER_QUANTITY,
            EntityDynamics.ALGEBRAIC,
            "Expression",
        ),
        (
            "obs",
            EntityCategory.OTHER_QUANTITY,
            EntityDynamics.ALGEBRAIC,
            "Observable",
        ),
        ("loc", EntityCategory.NON_QUANTITY, None, "Expression"),
        (
            "c",
            EntityCategory.COMPARTMENT,
            EntityDynamics.CONSTANT,
            "Compartment",
        ),
        (
            "c2",
            EntityCategory.COMPARTMENT,
            EntityDynamics.CONSTANT,
            "Compartment",
        ),
        ("A", EntityCategory.NON_QUANTITY, None, "Monomer"),
        ("r", EntityCategory.NON_QUANTITY, None, "Rule"),
        ("x", EntityCategory.NON_QUANTITY, None, "Tag"),
    ],
)
def test_pysb_components(pysb_model, id_, category, dynamics, native_type):
    assert pysb_model._get_entity(id_) == EntityInfo(
        id=id_,
        category=category,
        dynamics=dynamics,
        native_type=f"pysb:{native_type}",
    )


@pytest.mark.parametrize(
    "id_, dynamics",
    [
        # initial conditions
        ("A(b=None, s='u') ** c", EntityDynamics.DIFFERENTIAL),
        # site order does not matter
        ("A(s='u', b=None) ** c", EntityDynamics.DIFFERENTIAL),
        # fixed initial condition
        ("B(a=None) ** c", EntityDynamics.CONSTANT),
        ("B(a=None) ** c2", EntityDynamics.DIFFERENTIAL),
        # no initial conditions
        ("A(b=1, s='p') ** c % B(a=1) ** c", EntityDynamics.DIFFERENTIAL),
        ("A(b=None, s='p') ** c2", EntityDynamics.DIFFERENTIAL),
        # (state, bond) and MultiState
        (
            "A(b=None, s=('p', 1)) ** c % B(a=1) ** c",
            EntityDynamics.DIFFERENTIAL,
        ),
        ("C(x=MultiState('u', 'u')) ** c", EntityDynamics.DIFFERENTIAL),
        # fixed initial condition, equivalent pattern
        ("C(x=MultiState('p', 'u')) ** c", EntityDynamics.CONSTANT),
    ],
)
def test_pysb_species(pysb_model, id_, dynamics):
    assert pysb_model._get_entity(id_) == EntityInfo(
        id=id_,
        category=EntityCategory.SPECIES,
        dynamics=dynamics,
        native_type="pysb:species",
    )


@pytest.mark.parametrize(
    "id_",
    [
        # not concrete
        "A(b=None)",
        "C(x=MultiState('u'))",
        # PySB considers this concrete
        "A(b=MultiState(), s='u') ** c",
        # unpaired bond
        "A(b=1, s='u') ** c",
        # without compartment, although the model has compartments
        "A(b=None, s='u')",
        "B(a=None)",
        "A(b=1, s='p') % B(a=1)",
        # unknown monomer, compartment, or site
        "D()",
        "A(b=None, s='u') ** c3",
        "A(b=None, s='u', z=None)",
        "nonexistent",
    ],
)
def test_pysb_non_entities(pysb_model, id_):
    assert pysb_model._get_entity(id_) is None


def test_pysb_iter_entities(pysb_model):
    entities = assert_consistent(pysb_model)
    assert entities.keys() == {
        component.name for component in pysb_model.model.components
    } | {
        "A(b=None, s='u') ** c",
        "B(a=None) ** c",
        "B(a=None) ** c2",
        "C(x=MultiState('u', 'p')) ** c",
    }
    assert [
        e.id for e in pysb_model._iter_entities(["k", "B(a=None) ** c", "D()"])
    ] == ["k", "B(a=None) ** c"]


@pytest.mark.skipif(_locate_bng2() is None, reason="BioNetGen not available")
def test_pysb_independent_of_network_generation(pysb_model):
    from pysb.bng import generate_equations

    ids = [
        "A(b=None, s='u') ** c",
        "A(b=1, s='u') ** c % B(a=1) ** c",
        "A(b=None, s='p') ** c",
    ]
    before = list(pysb_model._iter_entities(ids))
    generate_equations(pysb_model.model)
    assert pysb_model.model.species
    assert list(pysb_model._iter_entities(ids)) == before


def test_pysb_species_without_compartments(clean_pysb_exports):
    model = pysb.Model(name="m")
    A = pysb.Monomer("A", ["s"], {"s": ["u", "p"]})
    pysb.Initial(A(s="u"), pysb.Parameter("A0", 1))
    pysb_model = PySBModel(model=model, model_id="m")
    for id_ in ("A(s='u')", "A(s='p')"):
        assert pysb_model._get_entity(id_) == EntityInfo(
            id=id_,
            category=EntityCategory.SPECIES,
            dynamics=EntityDynamics.DIFFERENTIAL,
            native_type="pysb:species",
        )
    assert pysb_model._get_entity("A(s='u') ** c") is None
