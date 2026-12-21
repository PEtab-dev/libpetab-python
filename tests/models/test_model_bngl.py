"""Tests for petab.v2.models.bngl_model"""

import os
import shutil
from pathlib import Path

import pytest

from petab._models.bngl_model import _read_with_bng
from petab.v2.models.bngl_model import (
    BngError,
    BnglEntities,
    BnglModel,
    _locate_bng2,
    parse_bngl,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:`parse_bngl` is deprecated:DeprecationWarning"
)

requires_bng = pytest.mark.skipif(
    _locate_bng2() is None, reason="BNG2.pl not available"
)

#: A self-contained BNGL model exercising every entity kind read by the
#: PEtab layer: parameters, a molecule type, a seed species, an observable,
#: and a global function (the parabola measurement model).
EXAMPLE_BNGL = Path(__file__).parent / "bngl" / "parabola.bngl"


@pytest.fixture(scope="module")
def model() -> BnglModel:
    return BnglModel.from_file(EXAMPLE_BNGL)


def test_parse_bngl():
    entities = parse_bngl(EXAMPLE_BNGL.read_text())
    assert isinstance(entities, BnglEntities)
    assert entities.parameters == {
        "v1": "5",
        "v2": "5",
        "v3": "5",
        "k_cond": "1",
    }
    assert entities.observable_names == {"x"}
    assert entities.function_names == {"y"}
    assert entities.molecule_type_names == {"counter"}
    assert entities.seed_species == {"counter()"}
    assert entities.compartment_names == frozenset()


@requires_bng
def test_expression_valued_parameter_is_not_evaluated():
    # A numeric RHS coerces to float; an expression RHS is not evaluated.
    model = BnglModel(
        "begin parameters\n base 2\n k_on 2*base\n"
        " m -1.5e-3\n inf 3\n k inf\nend parameters\n",
        model_id="m",
    )
    assert model.get_parameter_value("base") == 2.0
    for id_ in ("k_on", "k"):
        with pytest.raises(NotImplementedError):
            model.get_parameter_value(id_)
    with pytest.raises(ValueError):
        model.get_parameter_value("nope")
    # Expression-valued parameters are still enumerated, but have no value.
    assert set(model.get_parameter_ids()) == {"base", "k_on", "m", "inf", "k"}
    assert dict(model.get_free_parameter_ids_with_values()) == {
        "base": 2.0,
        "m": -1.5e-3,
        "inf": 3.0,
    }


# -- grammar hardening: block aliases + seed-species "$" clamp ---------------
# Kept in sync with PyBNF's sibling reader (pybnf/petab/_bngl.py, ADR-0026);
# these cases are the anchor that keeps the two block scanners from drifting.


def test_seed_species_dollar_clamp_is_stripped():
    # SeedSpeciesDefn = ["$"], Species, WS, MathExpression -- the "$" fixes the
    # concentration but is not part of the species identity, so the enumerated
    # state variable is the bare pattern (attached "$A()" and spaced "$ A()").
    entities = parse_bngl(
        "begin seed species\n $A() 100\n $ B() 0\n C() 5\nend seed species\n"
    )
    assert entities.seed_species == frozenset({"A()", "B()", "C()"})
    assert "$A()" not in entities.seed_species  # the marker never leaks


def test_rejected_block_aliases_are_not_honored():
    # The grammar doc lists `molecules`/`rules` as aliases, but BNG2.pl 2.9.3
    # REJECTS both ("Could not process block type"); only `species` is real. To
    # match the reference implementation the reader must NOT treat
    # `begin molecules`/`begin rules` as their canonical blocks.
    entities = parse_bngl("begin molecules\n A()\n B(x)\nend molecules\n")
    assert entities.molecule_type_names == frozenset()


def test_seed_species_block_alias():
    # `begin species` is BNG's short alias for `begin seed species` -- and the
    # "$" clamp is stripped under the alias spelling too.
    entities = parse_bngl("begin species\n $A() 100\n B() 0\nend species\n")
    assert entities.seed_species == frozenset({"A()", "B()"})


def test_line_continuation_is_joined():
    # A trailing "\" continues the logical line (BNG2.pl readFile). Without
    # joining, a continued parameter reads as the value "\"; the join
    # concatenates directly -- no space -- so a token split across the break
    # ("1e\"+"3" -> "1e3") rejoins, matching BNG2.pl.
    entities = parse_bngl(
        "begin parameters\n"
        "  minusb = \\\n(p4-1)/(p4*(1+p2))\n"  # continued expression value
        "  r 1e\\\n3\n"  # token split -> 1e3, no space
        "  a = 1+\\\n2+\\\n3\n"  # chained continuation
        "end parameters\n"
    )
    assert entities.parameters["minusb"] == "(p4-1)/(p4*(1+p2))"
    assert entities.parameters["r"] == "1e3"
    assert entities.parameters["a"] == "1+2+3"


def test_backslash_in_comment_is_not_a_continuation():
    # BNG2.pl strips the comment before testing for a trailing "\", so a "\"
    # inside a comment must not swallow the next line.
    entities = parse_bngl(
        "begin parameters\n k 1 # note \\\n j 2\nend parameters\n"
    )
    assert entities.parameters == {"k": "1", "j": "2"}


def test_indexed_declarations():
    # Legacy .net-style leading index (LineLabel = {Digit}, WS): the index must
    # not be read as the name.
    entities = parse_bngl(
        "begin parameters\n 1 L0 1\n 2 R0 2\nend parameters\n"
        "begin seed species\n 1 A() 100\n 2 B() 50\nend seed species\n"
    )
    assert entities.parameters == {"L0": "1", "R0": "2"}
    assert entities.seed_species == frozenset({"A()", "B()"})


def test_labeled_seed_species():
    # Named line label (LineLabel = Name, ":"): "CD14: CD14(...)" -- the label,
    # which here even equals the molecule name, must not be read as the
    # species. The label is stripped before the "$" clamp.
    entities = parse_bngl(
        "begin seed species\n"
        " CD14: CD14(TLR4,MD2) v1\n"
        " clamp: $MD2(x~0) v2\n"
        "end seed species\n"
    )
    assert entities.seed_species == frozenset({"CD14(TLR4,MD2)", "MD2(x~0)"})


def test_line_label_does_not_over_strip():
    # A normal `name value` param and an `@compartment:` species must be left
    # alone -- a compartment prefix carries "@", so it is not a bare label.
    entities = parse_bngl(
        "begin parameters\n NA = 6.02e23\n k1 1.0\nend parameters\n"
        "begin seed species\n @PM:Rec() 100\nend seed species\n"
    )
    assert entities.parameters == {"NA": "6.02e23", "k1": "1.0"}
    assert entities.seed_species == frozenset({"@PM:Rec()"})


def test_alias_does_not_shadow_the_canonical_block():
    # The `species` alias must not swallow the block whose name it is a
    # substring of: `seed species` and `molecule types` stay distinct.
    entities = parse_bngl(
        "begin molecule types\n Counter()\nend molecule types\n"
        "begin seed species\n $Counter() 1\nend seed species\n"
    )
    assert entities.molecule_type_names == frozenset({"Counter"})
    assert entities.seed_species == frozenset({"Counter()"})


@requires_bng
def test_entity_queries(model):
    # parameter, observable, global function, molecule type, seed species
    for entity in ("v1", "x", "y", "counter", "counter()"):
        assert model.has_entity_with_id(entity)
    for non_entity in ("obs_x", "nope"):
        assert not model.has_entity_with_id(non_entity)

    assert model.is_state_variable("counter()")
    assert not model.is_state_variable("v1")

    # parameters, observables, and global functions (BNG's ParamList)
    for symbol in ("x", "y", "v1"):
        assert model.symbol_allowed_in_observable_formula(symbol)
    for non_symbol in ("counter", "counter()", "nope"):
        assert not model.symbol_allowed_in_observable_formula(non_symbol)


def test_invalid_model_id_raises():
    with pytest.raises(ValueError, match="not a valid identifier"):
        BnglModel("", model_id="1nope")


def test_repr(model):
    assert repr(model) == "<BnglModel 'parabola'>"


@requires_bng
def test_is_valid(model):
    assert model.is_valid() is True
    assert BnglModel("", model_id="m").is_valid() is True


@requires_bng
def test_is_valid_detects_broken_model(monkeypatch):
    from petab._models import bngl_model

    calls = []

    def read_with_bng(text):
        calls.append(text)
        return _read_with_bng(text)

    monkeypatch.setattr(bngl_model, "_read_with_bng", read_with_bng)
    model = BnglModel(
        "begin functions\n f() = undefined_symbol\nend functions\n", "m"
    )
    assert model.is_valid() is False
    with pytest.raises(BngError, match="undefined_symbol") as exc_info:
        model.get_parameter_ids()
    # read only once
    assert len(calls) == 1
    assert model._get_read_error() == str(exc_info.value)

    # The cached error is not re-raised: its traceback and context would
    #  change with each raise.
    try:
        raise KeyError("unrelated")
    except KeyError:
        with pytest.raises(BngError) as exc_info2:
            model.get_parameter_ids()
    assert exc_info2.value is not exc_info.value
    assert str(exc_info2.value) == str(exc_info.value)
    assert exc_info2.value.__suppress_context__


@requires_bng
def test_actions_are_not_run():
    # This action fails if it is run.
    model = BnglModel(
        EXAMPLE_BNGL.read_text() + '\nsimulate({method=>"bogus"})\n', "m"
    )
    assert model.is_valid() is True


@requires_bng
def test_changing_text_rereads_model():
    model = BnglModel.from_file(EXAMPLE_BNGL)
    assert "k_new" not in model.get_parameter_ids()
    model.text = model.text.replace("k_cond 1", "k_cond 1\n k_new 2")
    assert "k_new" in model.get_parameter_ids()


@requires_bng
def test_special_characters_in_temporary_directory(tmp_path, monkeypatch):
    import tempfile

    tmp = tmp_path / 'it\'s "a" dir;'
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    model = BnglModel.from_file(EXAMPLE_BNGL)
    assert model.is_valid() is True
    assert "v1" in model.get_parameter_ids()


@pytest.mark.skipif(shutil.which("perl") is None, reason="needs perl")
@pytest.mark.parametrize("exit_code", [0, 2])
def test_bng_failure_is_not_an_invalid_model(tmp_path, monkeypatch, exit_code):
    # A BNG2.pl that fails without reporting a model error
    (tmp_path / "BNG2.pl").write_text(
        f'print STDERR "Can\'t locate Foo.pm in @INC\\n"; exit {exit_code};\n'
    )
    monkeypatch.setenv("BNGPATH", str(tmp_path))
    model = BnglModel.from_file(EXAMPLE_BNGL)
    with pytest.raises(RuntimeError, match="Can't locate Foo.pm"):
        model.is_valid()


@requires_bng
def test_bng_generated_names_are_skipped():
    model = BnglModel(
        "begin parameters\n a 2\n _k 1\n"
        # user names that look like generated ones
        " _rateLaw1 1\n _foo_local1 2\n _InitialConc2 3\n"
        "end parameters\n"
        "begin molecule types\n A(x)\nend molecule types\n"
        "begin observables\n Molecules o A()\nend observables\n"
        "begin seed species\n A(x) 2*a # _InitialConc1\nend seed species\n"
        "begin reaction rules\n"
        " A(x) -> 0 3\n A(x) <-> 0 1+a, o*2\n"
        "end reaction rules\n",
        model_id="m",
    )
    # BNG generates `_InitialConc1`, `_rateLaw2`, `_rateLaw3`, and the
    # function `_rateLaw4`
    assert set(model.get_parameter_ids()) == {
        *("a", "_k", "_rateLaw1", "_foo_local1", "_InitialConc2"),
    }
    for generated in ("_InitialConc1", "_rateLaw2", "_rateLaw3", "_rateLaw4"):
        assert not model.has_entity_with_id(generated)


@requires_bng
def test_bngpath_without_bng2(tmp_path, monkeypatch):
    # BNG2.pl from PATH, although BNGPATH is set
    bng2 = _locate_bng2()
    monkeypatch.setenv("BNGPATH", str(tmp_path))
    monkeypatch.setenv("PATH", str(Path(bng2).parent), prepend=os.pathsep)
    assert _locate_bng2() == str(Path(bng2).parent / "BNG2.pl")
    assert BnglModel.from_file(EXAMPLE_BNGL).is_valid() is True


@requires_bng
def test_bng2_symlink(tmp_path, monkeypatch):
    (tmp_path / "BNG2.pl").symlink_to(Path(_locate_bng2()).resolve())
    monkeypatch.delenv("BNGPATH", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    assert _locate_bng2() == str(tmp_path / "BNG2.pl")
    assert BnglModel.from_file(EXAMPLE_BNGL).is_valid() is True


def test_bng_required(monkeypatch):
    from petab._models import bngl_model

    monkeypatch.setattr(bngl_model, "_locate_bng2", lambda: None)
    model = BnglModel.from_file(EXAMPLE_BNGL)
    # loading works without BNG2.pl, querying the model does not
    assert model.model_id == "parabola"
    with pytest.raises(RuntimeError, match="BNG2.pl was not found"):
        model.get_parameter_ids()
    with pytest.raises(RuntimeError, match="BNG2.pl was not found"):
        model.is_valid()


def test_deprecations():
    text = EXAMPLE_BNGL.read_text()
    with pytest.warns(DeprecationWarning, match="parse_bngl"):
        entities = parse_bngl(text)
    with pytest.warns(DeprecationWarning, match="BnglEntities"):
        model = BnglModel(entities, model_id="m")
    assert model.text == text
    with pytest.warns(DeprecationWarning, match="BnglModel.model"):
        assert model.model == entities


def test_model_factory_routes_bngl():
    from petab.v2.models.model import model_factory

    model = model_factory(EXAMPLE_BNGL, "bngl")
    assert isinstance(model, BnglModel)
    assert model.type_id == "bngl"


@requires_bng
def test_full_petab_validation_is_clean():
    """A problem with a BNGL model passes all default validation tasks."""
    from petab.v2 import Problem
    from petab.v2.lint import ValidationIssueSeverity

    problem = Problem()
    problem.model = BnglModel.from_file(EXAMPLE_BNGL)
    for param in ("v1", "v2", "v3"):
        problem.add_parameter(param, estimate=True, lb=0, ub=10)
    # an observable and a global function of the model
    problem.add_observable("obs_x", "x", noise_formula="0.1")
    problem.add_observable("func_y", "y", noise_formula="0.1")
    problem.add_condition("cond1", k_cond=2)
    problem.add_experiment("exp1", 0, "cond1")
    for t in (0.0, 1.0, 2.0):
        for obs, value in (("obs_x", 1.0), ("func_y", 2.0)):
            problem.add_measurement(
                obs, time=t, measurement=value, experiment_id="exp1"
            )

    issues = [
        issue
        for issue in problem.validate()
        if issue.level >= ValidationIssueSeverity.ERROR
    ]
    assert issues == []


def test_unknown_parameter_type_raises(tmp_path):
    """Unknown BNG parameter types are not silently classified."""
    from petab._models.bngl_model import _parse_bng_xml

    xml_file = tmp_path / "model.xml"
    xml_file.write_text(
        '<sbml xmlns="http://www.sbml.org/sbml/level3"><model id="m">'
        "<ListOfParameters>"
        '<Parameter id="k1" type="Constant" value="1" expr="1"/>'
        '<Parameter id="k2" type="Variable" value="k1" expr="k1"/>'
        "</ListOfParameters></model></sbml>"
    )
    with pytest.raises(RuntimeError, match=r"\['Variable'\]"):
        _parse_bng_xml(xml_file, "")
