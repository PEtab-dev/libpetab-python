"""Tests for the classification of BNGL model entities."""

import pytest

from petab._models._entities import (
    EntityCategory,
    EntityDynamics,
    EntityInfo,
)
from petab.v2.models.bngl_model import BnglModel, _locate_bng2

from .test_model_entities import assert_consistent

pytestmark = pytest.mark.skipif(
    _locate_bng2() is None, reason="BNG2.pl not available"
)

BNGL_MODEL = """
begin model
begin molecule types
  A(b,s~u~p)
  B(a)
  X()
  L1: C(x~a~b)
end molecule types
begin compartments
  cyt 3 1
  mem 2 vol cyt
end compartments
begin observables
  Molecules obsA A()
  # same name as a molecule type
  Molecules X X()
end observables
begin parameters
  a 2
  b 2*a
  c 2^3
  d exp(1)
  # BNG computes these again when the parameters they refer to change
  e b
  h exp(a)
  vol 3
  # BNG treats these parameters as functions
  f obsA*2
  g f+1
  fw 2*later
  later 3
end parameters
begin functions
  fn() = obsA*a
  F1: fl() = obsA*3
  loc(x) = obsA(x)*2
end functions
begin seed species
  @cyt::A(s~u,b) a
  $B(a)@cyt 5
  @cyt::X 1
  1 @cyt::A(s~p,b!1).B(a!1) 1
end seed species
begin reaction rules
  A(b)@cyt + B(a)@cyt <-> A(b!1)@cyt.B(a!1)@cyt a, b
end reaction rules
end model
"""

PARAMETER = (EntityCategory.PARAMETER, EntityDynamics.CONSTANT)
DERIVED_PARAMETER = (EntityCategory.PARAMETER, EntityDynamics.ALGEBRAIC)
FUNCTION = (EntityCategory.OTHER_QUANTITY, EntityDynamics.ALGEBRAIC)
NON_QUANTITY = (EntityCategory.NON_QUANTITY, None)
COMPARTMENT = (EntityCategory.COMPARTMENT, EntityDynamics.CONSTANT)
SPECIES = (EntityCategory.SPECIES, EntityDynamics.DIFFERENTIAL)
FIXED_SPECIES = (EntityCategory.SPECIES, EntityDynamics.CONSTANT)


@pytest.fixture(scope="module")
def bngl_model() -> BnglModel:
    return BnglModel(BNGL_MODEL, model_id="m")


@pytest.mark.parametrize(
    "id_, expected, native_type",
    [
        *((id_, PARAMETER, "Parameter") for id_ in ("a", "c", "d", "vol")),
        # parameters defined by expressions of other parameters
        *((id_, DERIVED_PARAMETER, "Parameter") for id_ in ("b", "e", "h")),
        ("later", PARAMETER, "Parameter"),
        # parameters that BNG treats as functions: referring to an
        # observable, a function, or a parameter defined later
        *((id_, FUNCTION, "Function") for id_ in ("f", "g", "fw")),
        ("fn", FUNCTION, "Function"),
        # function with a line label
        ("fl", FUNCTION, "Function"),
        # function with arguments
        ("loc", NON_QUANTITY, "Function"),
        ("obsA", FUNCTION, "Observable"),
        # observable with the name of a molecule type
        ("X", FUNCTION, "Observable"),
        *((id_, COMPARTMENT, "Compartment") for id_ in ("cyt", "mem")),
        ("A", NON_QUANTITY, "MoleculeType"),
        # molecule type with a line label
        ("C", NON_QUANTITY, "MoleculeType"),
        # seed species, by their names in the generated network
        ("@cyt::A(b,s~u)", SPECIES, "Species"),
        ("@cyt::$B(a)", FIXED_SPECIES, "Species"),
        ("@cyt::X()", SPECIES, "Species"),
        ("@cyt::A(b!1,s~p).B(a!1)", SPECIES, "Species"),
    ],
)
def test_bngl_entities(bngl_model, id_, expected, native_type):
    category, dynamics = expected
    assert bngl_model._get_entity(id_) == EntityInfo(
        id=id_,
        category=category,
        dynamics=dynamics,
        native_type=f"bngl:{native_type}",
    )


@pytest.mark.parametrize(
    "id_",
    [
        # seed species as written in the model
        "@cyt::A(s~u,b)",
        "$B(a)@cyt",
        "@cyt::X",
        # species that are not seed species
        "@cyt::A(b!1,s~u).B(a!1)",
        # line labels
        "L1",
        "F1",
        # function argument
        "x",
        "nonexistent",
    ],
)
def test_bngl_non_entities(bngl_model, id_):
    assert bngl_model._get_entity(id_) is None


def test_bngl_iter_entities(bngl_model):
    entities = assert_consistent(bngl_model)
    assert entities.keys() == {
        *("a", "b", "c", "d", "e", "h", "vol", "later"),
        *("f", "g", "fw", "fn", "fl", "loc"),
        *("obsA", "X", "cyt", "mem", "A", "B", "C"),
        "@cyt::A(b,s~u)",
        "@cyt::$B(a)",
        "@cyt::X()",
        "@cyt::A(b!1,s~p).B(a!1)",
    }
    assert [e.id for e in bngl_model._iter_entities(["a", "x", "X", "a"])] == [
        "a",
        "X",
    ]


def test_bngl_parameters(bngl_model):
    """Parameters that BNG treats as functions are not parameters."""
    assert set(bngl_model.get_parameter_ids()) == {
        *("a", "b", "c", "d", "e", "h", "vol", "later"),
    }
    # not the parameters defined by expressions of other parameters
    assert set(bngl_model.get_valid_parameters_for_parameter_table()) == {
        *("a", "c", "d", "vol", "later"),
    }
    assert dict(bngl_model.get_free_parameter_ids_with_values()) == {
        "a": 2,
        "vol": 3,
        "later": 3,
    }
    assert set(bngl_model.get_valid_ids_for_condition_table()) == {
        *("a", "b", "c", "d", "e", "h"),
        "vol",
        "later",
        "cyt",
        "mem",
    }


def test_bngl_function_like_parameters_in_lint():
    """Parameters that BNG treats as functions are no valid condition targets
    or parameter table entries."""
    from petab.v2 import Problem
    from petab.v2.lint import (
        CheckAllParametersPresentInParameterTable,
        CheckModelEntityEligibility,
        CheckValidConditionTargets,
    )

    problem = Problem()
    problem.model = BnglModel(BNGL_MODEL, model_id="m")
    problem.add_condition("c1", a=2)
    for task in (CheckValidConditionTargets(), CheckModelEntityEligibility()):
        assert task.run(problem) is None

    problem.add_condition("c2", f=2)
    problem.add_parameter("g", estimate=False, nominal_value=1)
    issue = CheckValidConditionTargets().run(problem)
    assert issue.message == "Condition table contains invalid targets: {'f'}"
    issue = CheckAllParametersPresentInParameterTable().run(problem)
    assert issue.message == "Extraneous parameter(s) in parameter table: {'g'}"


def test_bngl_derived_parameters_in_lint():
    """Parameters defined by expressions of other parameters are no valid
    condition targets or parameter table entries; the parameters they refer
    to are."""
    from petab.v2 import Problem
    from petab.v2.lint import (
        CheckAllParametersPresentInParameterTable,
        CheckModelEntityEligibility,
    )

    problem = Problem()
    problem.model = BnglModel(BNGL_MODEL, model_id="m")
    problem.add_condition("c1", a=2)
    problem.add_parameter("vol", estimate=False, nominal_value=1)
    for task in (
        CheckModelEntityEligibility(),
        CheckAllParametersPresentInParameterTable(),
    ):
        assert task.run(problem) is None

    problem.add_condition("c2", b=2)
    issue = CheckModelEntityEligibility().run(problem)
    assert issue.message == (
        "`b` (bngl:Parameter) cannot be a condition target: "
        "the model defines its value algebraically."
    )

    problem.add_parameter("e", estimate=False, nominal_value=1)
    issue = CheckAllParametersPresentInParameterTable().run(problem)
    assert issue.message == "Extraneous parameter(s) in parameter table: {'e'}"
