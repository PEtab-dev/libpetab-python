"""Tests for petab.v1.models"""

import importlib
import sys
import warnings

import pytest

import petab.v1 as petab


@pytest.mark.parametrize("module", ["pysb_model", "bngl_model"])
def test_non_sbml_model_modules_deprecated(module):
    if module == "pysb_model":
        pytest.importorskip("pysb")
    name = f"petab.v1.models.{module}"
    # the warning is only issued on the first import
    sys.modules.pop(name, None)
    with pytest.deprecated_call(match=f"`{name}` is deprecated"):
        mod = importlib.import_module(name)
    # still works
    assert mod.__all__


def test_problem_with_pysb_model_deprecated(clean_pysb_exports):
    import pysb

    from petab.v2.models.pysb_model import PySBModel

    model = PySBModel(pysb.Model(name="m", base=None))
    with pytest.deprecated_call(match="with pysb models is deprecated"):
        problem = petab.Problem(model=model)
    assert problem.model is model


def test_problem_with_sbml_model_not_deprecated():
    from petab.v1.models.sbml_model import SbmlModel

    model = SbmlModel.from_antimony("x = 1")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        problem = petab.Problem(model=model)
    assert problem.model is model
