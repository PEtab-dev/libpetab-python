"""BNGL (BioNetGen Language) model support for PEtab.

Adds a ``bngl`` model type, so a PEtab problem declaring ``language: bngl``
can be loaded and validated.

:class:`BnglModel` reads the model structure from BioNetGen:
``BNG2.pl`` reads the model and writes it as BioNetGen XML, without
generating the reaction network or running the model's actions.
``BNG2.pl`` is located via the ``BNGPATH`` environment variable or ``PATH``
and is run with ``perl``. It is only run when the model is queried,
so loading and writing a PEtab problem work without it.

Seed species are referred to by the names that BNG uses in the generated
reaction network, e.g., ``@c::A(b,s~u)`` for ``A(s~u,b)@c``.
Other species are not known without network generation.

Examples
--------

For example BNGL PEtab v2 problems, see the `PyBioNetFit
<https://github.com/lanl/PyBNF>`_ `tutorials
<https://github.com/lanl/PyBNF/tree/main/examples/tutorial/>`_.
"""

from __future__ import annotations

import functools
import itertools
import logging
import os
import re
import shutil
import subprocess
import tempfile
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .._utils import _generate_path
from ..v1.lint import is_valid_identifier
from . import MODEL_TYPE_BNGL
from ._entities import EntityCategory, EntityDynamics, EntityInfo
from .model import Model

__all__ = ["BngError", "BnglEntities", "BnglModel", "parse_bngl"]

logger = logging.getLogger(__name__)

#: The three keywords that open an observable declaration line.
_OBS_KEYWORDS = frozenset({"Molecules", "Species", "Counter"})

#: Short spellings BNG2.pl accepts for a block's canonical (long) name; either
#: spelling opens and closes the same block. The grammar doc
#: (``BNG_vscode_extension/docs/bngl-grammar.md``) also lists ``molecules`` and
#: ``rules``, but BNG2.pl 2.9.3 -- the reference this reader targets -- rejects
#: both ("Could not process block type"), so honoring them would accept models
#: BNG2.pl refuses. Only ``species`` (for ``seed species``, also BNG2.pl's own
#: canonical output spelling) is real.
_BLOCK_ALIASES = {
    "seed species": ("species",),
}


@dataclass(frozen=True)
class BnglEntities:
    """The named entities of a BNGL model, as read by :func:`parse_bngl`.

    .. deprecated:: 0.12.0
       :class:`BnglModel` reads models via ``BNG2.pl``.

    :ivar text: The verbatim BNGL model text.
    :ivar parameters: Maps a parameter name to its raw right-hand side -- a
        number (``"5"``, ``"6.02e23"``) or an expression (``"2*base"``),
        kept verbatim; numeric coercion is the caller's job.
    :ivar observable_names: Bare observable names.
    :ivar function_names: Bare global-function names (without ``()``).
    :ivar molecule_type_names: Bare molecule-type names.
    :ivar seed_species: Concrete seed-species pattern strings (verbatim).
    :ivar compartment_names: Bare compartment names.
    """

    text: str
    parameters: dict[str, str]
    observable_names: frozenset[str]
    function_names: frozenset[str]
    molecule_type_names: frozenset[str]
    seed_species: frozenset[str]
    compartment_names: frozenset[str]


def parse_bngl(text: str) -> BnglEntities:
    """Parse BNGL ``text`` into a :class:`BnglEntities`.

    .. deprecated:: 0.12.0
       :class:`BnglModel` reads models via ``BNG2.pl``.

    A stdlib ``begin``/``end <block>`` scanner -- no BNG2.pl, no network
    generation. Sufficient for PEtab validation, which only introspects the
    model's declared entities.

    :param text: The BNGL model text.
    :returns: The model's named entities.
    """
    warnings.warn(
        "`parse_bngl` is deprecated. `BnglModel` reads models via BNG2.pl.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _parse_bngl(text)


def _parse_bngl(text: str) -> BnglEntities:
    """:func:`parse_bngl` without the deprecation warning."""
    parameters: dict[str, str] = {}
    for line in _block_lines(text, "parameters"):
        name_value = _parameter_name_value(line)
        if name_value is not None:
            parameters[name_value[0]] = name_value[1]
    return BnglEntities(
        text=text,
        parameters=parameters,
        observable_names=_names(text, "observables", _observable_name),
        function_names=_names(text, "functions", _function_name),
        molecule_type_names=_names(
            text, "molecule types", _molecule_type_name
        ),
        seed_species=_names(text, "seed species", _seed_species_pattern),
        compartment_names=_names(text, "compartments", _compartment_name),
    )


def _names(text: str, block_name: str, extractor) -> frozenset[str]:
    """The non-empty names ``extractor`` yields over a block's lines."""
    return frozenset(
        name
        for name in (
            extractor(line) for line in _block_lines(text, block_name)
        )
        if name
    )


def _logical_lines(text: str) -> list[str]:
    """The comment-stripped *logical* lines of ``text`` -- physical lines with
    BNGL line continuations joined.

    Mirrors BNG2.pl's ``readFile`` (``Perl2/BNGModel.pm``): strip the ``#``
    comment first, then while the line ends with ``\\`` (as its last
    non-whitespace character) drop that ``\\`` and append the next
    comment-stripped physical line *directly* -- no separating space, so a
    token split across the break (``1e\\`` + ``3`` -> ``1e3``) rejoins.
    Without this, a continued parameter / function / observable is truncated at
    the ``\\`` (e.g. a ``k = \\`` line would read as the value ``"\\"``).
    """
    raw_lines = text.splitlines()
    out = []
    i, n = 0, len(raw_lines)
    while i < n:
        line = raw_lines[i].split("#", 1)[0]
        i += 1
        while re.search(r"\\\s*$", line):
            line = re.sub(r"\\\s*$", "", line)
            if i >= n:
                break  # a dangling continuation at EOF
            line += raw_lines[i].split("#", 1)[0]
            i += 1
        out.append(line.strip())
    return out


def _block_lines(text: str, block_name: str) -> list[str]:
    """The comment-stripped, non-blank lines inside ``begin``/``end``.

    ``block_name`` is the canonical (long) spelling; a BNG2.pl-accepted alias
    for it (only ``species`` for ``seed species``; see :data:`_BLOCK_ALIASES`)
    opens and closes the same block. Lines are logical lines -- continuations
    joined (see :func:`_logical_lines`).
    """
    names = "|".join(
        re.escape(name)
        for name in (block_name, *_BLOCK_ALIASES.get(block_name, ()))
    )
    begin = re.compile(rf"^begin\s+(?:{names})\b", re.IGNORECASE)
    end = re.compile(rf"^end\s+(?:{names})\b", re.IGNORECASE)
    lines = []
    in_block = False
    for line in _logical_lines(text):
        if begin.match(line):
            in_block = True
        elif end.match(line):
            in_block = False
        elif in_block and line:
            lines.append(line)
    return lines


def _strip_line_label(line: str) -> str:
    """Drop a leading BNGL line label so the entity, not the label, is read.

    ``LineLabel = {Digit}, WS | Name, ":", [WS]`` (grammar) -- either a numeric
    index (the legacy ``.net``-style ``1 L0 1`` form) or a named label
    (``CD14: CD14(...)``). A valid BNGL identifier starts with a letter, so a
    leading digit-run is always an index; a compartment prefix is ``@Name:``
    (with the ``@``), so a bare ``Name:`` at line start is unambiguously a
    label.
    """
    match = re.match(r"^\d+\s+(.*)$", line) or re.match(
        r"^[A-Za-z]\w*:\s+(.*)$", line
    )
    return match.group(1) if match else line


def _parameter_name_value(line: str) -> tuple[str, str] | None:
    """``(name, rhs)`` for a ``[LineLabel] Name (WS|"=") MathExpr`` line."""
    line = _strip_line_label(line)
    match = re.match(r"^(\w+)\s*=\s*(.+)$", line) or re.match(
        r"^(\w+)\s+(.+)$", line
    )
    return (match.group(1), match.group(2).strip()) if match else None


def _observable_name(line: str) -> str | None:
    """The name in a ``<keyword> <name> <pattern>`` observable line."""
    tokens = line.split()
    if len(tokens) >= 2 and tokens[0] in _OBS_KEYWORDS:
        return tokens[1]
    return None


def _function_name(line: str) -> str | None:
    """The name in a ``<name>() = ...`` global-function line."""
    match = re.match(r"(\w+)\s*\(", line) or re.match(r"(\w+)\s*=", line)
    return match.group(1) if match else None


def _molecule_type_name(line: str) -> str | None:
    """The name in a ``<name>(...)`` molecule-type line."""
    match = re.match(r"(\w+)", line)
    return match.group(1) if match else None


def _seed_species_pattern(line: str) -> str | None:
    """The species pattern in a ``[LineLabel] ["$"] <pattern> <value>`` line.

    A leading line label (numeric index ``1 A() 100`` or named
    ``CD14: CD14(...)``; see :func:`_strip_line_label`) is dropped first so the
    label is not mistaken for the species. A leading ``$`` (the fixed/clamped-
    concentration marker, ``SeedSpeciesDefn = ["$"], Species, WS,
    MathExpression``) is a modifier, not part of the species identity, so it
    too is stripped: ``$counter() 10``
    enumerates the state variable ``counter()``.
    """
    line = _strip_line_label(line)
    if line.startswith("$"):
        line = line[1:].lstrip()
    tokens = line.split()
    return tokens[0] if tokens else None


def _compartment_name(line: str) -> str | None:
    """The name in a ``<name> <dims> <size> [outside]`` line."""
    tokens = line.split()
    return tokens[0] if tokens else None


class BnglModel(Model):
    """PEtab wrapper for BNGL models.

    The model structure is read via ``BNG2.pl`` when it is first needed
    (see the module documentation).

    :param model: The BNGL model text. Passing a :class:`BnglEntities` is
        deprecated.
    :param model_id: The model ID.
    :param rel_path: The path of the model file, relative to ``base_path``.
    :param base_path: The base path for ``rel_path``.
    """

    type_id = MODEL_TYPE_BNGL

    def __init__(
        self,
        model: str | BnglEntities,
        model_id: str | None = None,
        rel_path: Path | str | None = None,
        base_path: str | Path | None = None,
    ):
        super().__init__()

        self.rel_path = rel_path
        self.base_path = base_path

        if isinstance(model, BnglEntities):
            warnings.warn(
                "Passing a `BnglEntities` to `BnglModel` is deprecated. "
                "Pass the model text instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            model = model.text
        self.text = model
        self._model_id = model_id

        if not is_valid_identifier(self._model_id):
            raise ValueError(
                f"Model ID '{self._model_id}' is not a valid identifier. "
                "Either provide a valid identifier or rename the model file "
                "to a valid PEtab model identifier."
            )

    @property
    def model(self) -> BnglEntities:
        """The entities read by :func:`parse_bngl`.

        .. deprecated:: 0.12.0
           :func:`parse_bngl` is deprecated.
        """
        warnings.warn(
            "`BnglModel.model` is deprecated. Use `BnglModel.text` for the "
            "model text.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _parse_bngl(self.text)

    @staticmethod
    def from_file(
        filepath_or_buffer,
        model_id: str | None = None,
        base_path: str | Path | None = None,
    ) -> BnglModel:
        path = Path(_generate_path(filepath_or_buffer, base_path))
        text = path.read_text(encoding="utf-8", errors="replace")
        return BnglModel(
            model=text,
            model_id=model_id or path.stem,
            rel_path=filepath_or_buffer,
            base_path=base_path,
        )

    def to_file(self, filename: str | Path | None = None) -> None:
        target = filename or _generate_path(self.rel_path, self.base_path)
        with open(target, "w", encoding="utf-8") as f:
            f.write(self.text)

    @property
    def text(self) -> str:
        """The BNGL model text."""
        return self._text

    @text.setter
    def text(self, text: str) -> None:
        self._text = text
        self.__dict__.pop("_bng_result", None)

    @property
    def model_id(self):
        return self._model_id

    @model_id.setter
    def model_id(self, model_id):
        self._model_id = model_id

    @property
    def _bng(self) -> _BngModelInfo:
        """The model structure, as read by ``BNG2.pl``.

        :raises BngError: If ``BNG2.pl`` cannot read the model.
        """
        if isinstance(result := self._bng_result, BngError):
            # A new instance, since re-raising the cached one would extend
            #  its traceback and change its context
            raise BngError(str(result)) from None
        return result

    @functools.cached_property
    def _bng_result(self) -> _BngModelInfo | BngError:
        # An invalid model is cached as well, to run BNG only once.
        try:
            return _read_with_bng(self.text)
        except BngError as e:
            return e

    def get_parameter_ids(self) -> Iterable[str]:
        return list(self._bng.parameters)

    def get_parameter_value(self, id_: str) -> float:
        try:
            expr = self._bng.parameters[id_]
        except KeyError as e:
            raise ValueError(f"Parameter {id_} does not exist.") from e
        if (value := _number(expr)) is None:
            raise NotImplementedError(
                f"Parameter '{id_}' has an expression value '{expr}'. "
                "Evaluating BNGL parameter expressions is not supported."
            )
        return value

    def get_free_parameter_ids_with_values(
        self,
    ) -> Iterable[tuple[str, float]]:
        # Parameter expressions are not evaluated.
        return [
            (name, value)
            for name, expr in self._bng.parameters.items()
            if (value := _number(expr)) is not None
        ]

    def get_valid_parameters_for_parameter_table(self) -> Iterable[str]:
        bng = self._bng
        return [p for p in bng.parameters if p not in bng.derived_parameters]

    def has_entity_with_id(self, entity_id) -> bool:
        return self._bng.classify(entity_id) is not None

    def get_valid_ids_for_condition_table(self) -> Iterable[str]:
        return list(self._bng.parameters) + list(self._bng.compartments)

    def symbol_allowed_in_observable_formula(self, id_: str) -> bool:
        bng = self._bng
        return (
            id_ in bng.parameters
            or id_ in bng.observables
            or id_ in bng.functions
        )

    def is_state_variable(self, id_: str) -> bool:
        # Only the seed species are known without network generation.
        return id_ in self._bng.species

    def is_valid(self) -> bool:
        """Check whether ``BNG2.pl`` can read the model.

        :raises RuntimeError: If ``BNG2.pl`` is not available or fails for
            other reasons than an invalid model.
        """
        try:
            _ = self._bng
        except BngError as e:
            logger.error(str(e))
            return False
        return True

    def _get_read_error(self) -> str | None:
        """Get the error messages of ``BNG2.pl``, if it cannot read the model.

        Also returns an error if ``BNG2.pl`` or Perl is not available.

        :raises RuntimeError: If ``BNG2.pl`` fails for other reasons than an
            invalid model.
        """
        try:
            result = self._bng_result
        except _BngNotAvailableError as e:
            return str(e)
        if isinstance(result, BngError):
            return str(result)
        return None

    def _iter_entities(
        self, ids: Iterable[str] | None = None
    ) -> Iterator[EntityInfo]:
        """Iterate over the entities of the model.

        Entities are classified as BNG reads them:
        parameters are model parameters, constant if their value is a
        number or an expression of numbers, and algebraic if their value is
        an expression of other parameters, because BNG computes their value
        again whenever one of these parameters changes;
        parameters that BNG treats as functions (e.g., because they refer
        to observables) and functions without arguments are algebraic
        quantities, as are observables;
        compartments are compartments; their size is constant (BNG computes
        a size that refers to parameters again when these parameters
        change, but its XML only contains the evaluated size);
        seed species are species, constant if their amount is fixed
        (``$``), and differential otherwise;
        functions with arguments and molecule types are non-quantities.

        Other species are not included: they are not known without network
        generation.

        See :meth:`petab._models.model.Model._iter_entities`.
        """
        bng = self._bng
        if ids is None:
            ids = itertools.chain(
                bng.parameters,
                bng.functions,
                sorted(bng.observables),
                sorted(bng.compartments),
                bng.species,
                sorted(bng.molecule_types),
            )
        for id_ in dict.fromkeys(ids):
            if (info := bng.classify(id_)) is not None:
                yield info


def _number(expr: str) -> float | None:
    """The value of a number literal, or ``None`` for other expressions.

    Unlike :func:`float`, this does not accept, e.g., ``inf`` or ``nan``,
    which are parameter names in BNGL.
    """
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", expr.strip()):
        return float(expr)
    return None


class BngError(ValueError):
    """``BNG2.pl`` could not read a BNGL model."""


class _BngNotAvailableError(RuntimeError):
    """``BNG2.pl`` or Perl is not available."""


@dataclass(frozen=True)
class _BngModelInfo:
    """The structure of a BNGL model, as written by ``BNG2.pl``.

    :ivar parameters: Parameter names and their expressions. Without the
        parameters that BNG treats as functions.
    :ivar derived_parameters: The names of the parameters whose expressions
        refer to other parameters.
    :ivar functions: Function names (including parameters that BNG treats
        as functions) and whether the function has arguments.
    :ivar observables: Observable names.
    :ivar compartments: Compartment names.
    :ivar molecule_types: Molecule type names.
    :ivar species: Seed species names, as in the generated network, and
        whether their amount is fixed.
    """

    parameters: dict[str, str]
    derived_parameters: frozenset[str]
    functions: dict[str, bool]
    observables: frozenset[str]
    compartments: frozenset[str]
    molecule_types: frozenset[str]
    species: dict[str, bool]

    def classify(self, id_: str) -> EntityInfo | None:
        """Classify a name, or return ``None`` if it is not an entity.

        If an observable and a molecule type have the same name, the name
        refers to the observable.
        """
        if id_ in self.parameters:
            category = EntityCategory.PARAMETER
            dynamics = (
                EntityDynamics.ALGEBRAIC
                if id_ in self.derived_parameters
                else EntityDynamics.CONSTANT
            )
            native_type = "Parameter"
        elif (has_arguments := self.functions.get(id_)) is not None:
            native_type = "Function"
            if has_arguments:
                category = EntityCategory.NON_QUANTITY
                dynamics = None
            else:
                category = EntityCategory.OTHER_QUANTITY
                dynamics = EntityDynamics.ALGEBRAIC
        elif id_ in self.observables:
            category = EntityCategory.OTHER_QUANTITY
            dynamics = EntityDynamics.ALGEBRAIC
            native_type = "Observable"
        elif id_ in self.compartments:
            category = EntityCategory.COMPARTMENT
            dynamics = EntityDynamics.CONSTANT
            native_type = "Compartment"
        elif (fixed := self.species.get(id_)) is not None:
            category = EntityCategory.SPECIES
            dynamics = (
                EntityDynamics.CONSTANT
                if fixed
                else EntityDynamics.DIFFERENTIAL
            )
            native_type = "Species"
        elif id_ in self.molecule_types:
            category = EntityCategory.NON_QUANTITY
            dynamics = None
            native_type = "MoleculeType"
        else:
            return None
        return EntityInfo(
            id=id_,
            category=category,
            dynamics=dynamics,
            native_type=f"bngl:{native_type}",
        )


def _read_with_bng(text: str) -> _BngModelInfo:
    """Read a BNGL model via ``BNG2.pl``, without network generation.

    :raises BngError: If ``BNG2.pl`` cannot read the model.
    :raises RuntimeError: If ``BNG2.pl`` is not available or fails for other
        reasons.
    """
    bng2 = _locate_bng2()
    if bng2 is None:
        raise _BngNotAvailableError(
            "BNGL models require BioNetGen. BNG2.pl was not found via the "
            "BNGPATH environment variable or PATH."
        )
    if (perl := shutil.which("perl")) is None:
        raise _BngNotAvailableError(
            "BNGL models require BioNetGen, which needs Perl."
        )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "model.bngl").write_text(text, encoding="utf-8")
        # Relative path: the temporary directory is not quoted for BNG.
        (tmp / "read.bngl").write_text(
            'readFile({file=>"model.bngl",skip_actions=>1})\n'
            "writeXML({evaluate_expressions=>0})\n",
            encoding="utf-8",
        )
        try:
            result = subprocess.run(  # noqa: S603
                [perl, bng2, "--outdir", ".", "read.bngl"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                cwd=tmp,
                check=False,
                # BNG2.pl loads its modules from BNGPATH, if set. Resolved,
                #  since BNG2.pl may be a symlink.
                env=os.environ | {"BNGPATH": str(Path(bng2).resolve().parent)},
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"Running {bng2} failed: {e}") from e
        xml_file = tmp / "read.xml"
        if result.returncode == 0 and xml_file.is_file():
            return _parse_bng_xml(xml_file, text)
        if result.returncode != 0 and (
            messages := [
                line
                for line in result.stdout.splitlines()
                + result.stderr.splitlines()
                if line.startswith(("ABORT", "ERROR"))
            ]
        ):
            raise BngError(
                "BNG2.pl could not read the BNGL model:\n"
                + "\n".join(messages)
            )
        output = (result.stdout + result.stderr).splitlines()
        raise RuntimeError(
            f"Running {bng2} failed (exit code {result.returncode}):\n"
            + "\n".join(output[-10:])
        )


#: Names of the parameters and functions that BNG generates when reading a
#: model (see ``getName`` calls in BNG's ``Perl2/RateLaw.pm`` and
#: ``Perl2/SpeciesList.pm``). BNG does not reuse names defined in the model.
_BNG_GENERATED_NAME = re.compile(
    r"_(rateLaw|InitialConc|localFuncL|localFuncR|Aphi_|AEact0_)\d+$"
)


def _parse_bng_xml(xml_file: Path, text: str) -> _BngModelInfo:
    """Read the model structure from a BioNetGen XML file.

    Parameters and functions that BNG generates (e.g., ``_rateLaw1`` for
    rate laws that are not given by name) are skipped.

    :param xml_file: The XML file written by ``BNG2.pl``.
    :param text: The BNGL model text, to tell generated names from names
        defined in the model.
    """
    # written by BNG2.pl, not untrusted XML
    root = ET.parse(xml_file).getroot()  # noqa: S314
    if (model := root.find("{*}model")) is None:
        raise RuntimeError(f"Unexpected BioNetGen XML: {xml_file}")
    words = set(re.findall(r"\w+", re.sub(r"#.*", "", text)))

    def generated(name: str) -> bool:
        return bool(_BNG_GENERATED_NAME.match(name)) and name not in words

    def elements(path: str) -> list[ET.Element]:
        return model.findall("/".join(f"{{*}}{tag}" for tag in path.split()))

    parameters = [
        p
        for p in elements("ListOfParameters Parameter")
        if not generated(p.get("id"))
    ]
    # With `evaluate_expressions=>0`, BNG writes the type
    #  `ConstantExpression` for parameters whose expressions refer to other
    #  parameters, and `Constant` for all others.
    if unknown := {p.get("type") for p in parameters} - {
        "Constant",
        "ConstantExpression",
    }:
        raise RuntimeError(
            "Unexpected parameter types in BioNetGen XML: "
            f"{sorted(map(str, unknown))}"
        )
    return _BngModelInfo(
        parameters={
            p.get("id"): p.get("expr", p.get("value")) for p in parameters
        },
        derived_parameters=frozenset(
            p.get("id")
            for p in parameters
            if p.get("type") == "ConstantExpression"
        ),
        functions={
            f.get("id"): f.find("{*}ListOfArguments/{*}Argument") is not None
            for f in elements("ListOfFunctions Function")
            if not generated(f.get("id"))
        },
        observables=frozenset(
            o.get("name") for o in elements("ListOfObservables Observable")
        ),
        compartments=frozenset(
            c.get("id") for c in elements("ListOfCompartments compartment")
        ),
        molecule_types=frozenset(
            m.get("id") for m in elements("ListOfMoleculeTypes MoleculeType")
        ),
        species={
            s.get("name"): s.get("Fixed") == "1"
            for s in elements("ListOfSpecies Species")
        },
    )


def _locate_bng2() -> str | None:
    """A path to ``BNG2.pl`` via ``BNGPATH`` or ``PATH``, else ``None``."""
    bngpath = os.environ.get("BNGPATH")
    if bngpath:
        candidate = Path(bngpath) / "BNG2.pl"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("BNG2.pl")
