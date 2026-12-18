"""Tests for petab._models.sbml_model"""

import logging
from copy import deepcopy

import libsbml
import pytest

from petab._models.sbml_model import SbmlModel

#: An SBML model whose assignment rule refers to an undefined symbol.
INVALID_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3"
      version="2">
  <model id="m">
    <listOfParameters>
      <parameter id="k1" value="1" constant="true"/>
      <parameter id="x" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci> k1 </ci><ci> undefined_symbol </ci></apply>
        </math>
      </assignmentRule>
    </listOfRules>
  </model>
</sbml>
"""


def _errors(model: SbmlModel) -> list[str]:
    return [
        message
        for level, message in model._get_validation_issues()
        if level >= logging.ERROR
    ]


def test_validation_errors(caplog):
    """Validation reflects the current model and does not change it."""
    model = SbmlModel.from_string(INVALID_SBML)
    errors = _errors(model)
    assert len(errors) == 1, errors
    assert "'undefined_symbol'" in errors[0]
    with caplog.at_level(logging.ERROR):
        assert model.is_valid() is False
    assert [r.getMessage() for r in caplog.records] == errors
    # libSBML would skip later checks if the error log had errors
    assert model.sbml_model.getSBMLDocument().getNumErrors() == 0

    rule = model.sbml_model.getAssignmentRuleByVariable("x")
    rule.setMath(libsbml.parseL3Formula("k1"))
    assert _errors(model) == []
    assert model.is_valid() is True

    rule.setMath(libsbml.parseL3Formula("other_undefined"))
    errors = _errors(model)
    assert len(errors) == 1, errors
    assert "'other_undefined'" in errors[0]
    assert model.is_valid() is False


@pytest.mark.parametrize("arguments", ["document", "model", "both"])
def test_validation_initial_error_log(arguments):
    """Entries in the document's error log at creation are reported."""
    # parse error
    document = libsbml.readSBMLFromString(
        INVALID_SBML.replace('<model id="m">', '<model id="m" bogus="1">')
    )
    assert document.getNumErrors() == 1
    if arguments == "document":
        model = SbmlModel(sbml_document=document)
    elif arguments == "model":
        model = SbmlModel(sbml_model=document.getModel())
    else:
        # the model's document is used
        other_document = libsbml.readSBMLFromString(INVALID_SBML)
        model = SbmlModel(
            sbml_model=document.getModel(), sbml_document=other_document
        )
    errors = _errors(model)
    assert len(errors) == 2, errors
    assert "bogus" in errors[0]
    assert "'undefined_symbol'" in errors[1]

    # earlier consistency check: reported once
    document = libsbml.readSBMLFromString(INVALID_SBML)
    document.checkConsistency()
    assert document.getNumErrors() == 1
    model = SbmlModel(sbml_document=document)
    errors = _errors(model)
    assert len(errors) == 1, errors
    # also after copying, which changes the line numbers
    assert len(_errors(deepcopy(model))) == 1
    # ... and also after fixing the model, as it might be a parse error
    model.sbml_model.getAssignmentRuleByVariable("x").setMath(
        libsbml.parseL3Formula("k1")
    )
    assert _errors(model) == errors


def test_validation_unparseable():
    model = SbmlModel.from_string("<sbml>broken", model_id="m")
    assert model.sbml_model is None
    errors = _errors(model)
    assert len(errors) == 1, errors
    assert "XML content is not well-formed" in errors[0]
    assert model._get_read_error() == errors[0]
    assert model.is_valid() is False
    assert _errors(deepcopy(model)) == errors

    # a document without a model
    model = SbmlModel(sbml_document=libsbml.SBMLDocument(3, 2), model_id="m")
    assert model._get_read_error() == (
        "The SBML document does not contain a model."
    )
    assert _errors(model) == [model._get_read_error()]
    assert model.is_valid() is False

    # readable models
    model = SbmlModel.from_string(INVALID_SBML)
    assert model._get_read_error() is None


def test_model_without_document():
    assert SbmlModel(sbml_model=libsbml.Model(3, 2)).model_id == ""


def test_validation_parse_errors():
    """Errors found when parsing the model are reported."""
    sbml = INVALID_SBML.replace('<model id="m">', '<model id="m" bogus="1">')
    model = SbmlModel.from_string(sbml)
    # fix the consistency error
    model.sbml_model.getAssignmentRuleByVariable("x").setMath(
        libsbml.parseL3Formula("k1")
    )
    errors = _errors(model)
    assert len(errors) == 1, errors
    assert "bogus" in errors[0]
    assert model.is_valid() is False
    # also after copying, which serializes the model
    model_copy = deepcopy(model)
    assert _errors(model_copy) == errors
    assert model_copy.is_valid() is False

    # not after replacing the document
    for m in (model, model_copy):
        valid = SbmlModel.from_string(sbml.replace(' bogus="1"', ""))
        m.sbml_document = valid.sbml_document
        m.sbml_model = valid.sbml_model
        assert _errors(m) != []  # undefined_symbol
        m.sbml_model.getAssignmentRuleByVariable("x").setMath(
            libsbml.parseL3Formula("k1")
        )
        assert _errors(m) == []
        assert m.is_valid() is True
        # also not after copying
        assert _errors(deepcopy(m)) == []
