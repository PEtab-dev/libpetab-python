"""PEtab model abstraction"""

from __future__ import annotations

import abc
import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._entities import EntityInfo

__all__ = ["Model", "model_factory"]


class Model(abc.ABC):
    """Base class for wrappers for any PEtab-supported model type"""

    @abc.abstractmethod
    def __init__(self): ...

    def __repr__(self):
        return f"<{self.__class__.__name__} {self.model_id!r}>"

    @staticmethod
    @abc.abstractmethod
    def from_file(
        filepath_or_buffer: Any,
        model_id: str,
        base_path: str | Path | None = None,
    ) -> Model:
        """Load the model from the given path/URL

        :param filepath_or_buffer:
            Absolute or relative path/URL to the model file.
            If relative, it is interpreted relative to `base_path`, if given.
        :param base_path: Base path for relative paths in the model file.
        :param model_id: Model ID
        :returns: A ``Model`` instance holding the given model
        """
        ...

    @abc.abstractmethod
    def to_file(self, filename: str | Path | None = None):
        """Save the model to the given file

        :param filename: Destination filename
        """
        ...

    @classmethod
    @property
    @abc.abstractmethod
    def type_id(cls): ...

    @property
    @abc.abstractmethod
    def model_id(self): ...

    @abc.abstractmethod
    def get_parameter_value(self, id_: str) -> float:
        """Get a parameter value

        :param id_: ID of the parameter whose value is to be returned
        :raises ValueError: If no parameter with the given ID exists
        :returns: The value of the given parameter as specified in the model
        """
        ...

    @abc.abstractmethod
    def get_free_parameter_ids_with_values(
        self,
    ) -> Iterable[tuple[str, float]]:
        """Get free model parameters along with their values

        Returns:
            Iterator over tuples of (parameter_id, parameter_value)
        """
        ...

    @abc.abstractmethod
    def get_parameter_ids(self) -> Iterable[str]:
        """Get all parameter IDs from this model

        :returns: Iterator over model parameter IDs
        """
        ...

    @abc.abstractmethod
    def has_entity_with_id(self, entity_id) -> bool:
        """Check if there is a model entity with the given ID

        :param entity_id: ID to check for
        :returns:
            ``True``, if there is an entity with the given ID,
            ``False`` otherwise
        """
        ...

    @abc.abstractmethod
    def get_valid_parameters_for_parameter_table(self) -> Iterable[str]:
        """Get IDs of all parameters that are allowed to occur in the PEtab
        parameters table

        :returns: Iterator over parameter IDs
        """
        ...

    @abc.abstractmethod
    def get_valid_ids_for_condition_table(self) -> Iterable[str]:
        """Get IDs of all model entities that are allowed to occur as columns
        in the PEtab conditions table.

        :returns: Iterator over model entity IDs
        """
        ...

    @abc.abstractmethod
    def symbol_allowed_in_observable_formula(self, id_: str) -> bool:
        """Check if the given ID is allowed to be used in observable and noise
        formulas

        :returns: ``True``, if allowed, ``False`` otherwise
        """
        ...

    @abc.abstractmethod
    def is_valid(self) -> bool:
        """Validate this model

        :returns:
            `True` if the model is valid, `False` if there are errors in
            this model
        """
        ...

    def _get_read_error(self) -> str | None:
        """Get the error that prevents reading the model, if any.

        E.g., if the model file could not be parsed, or if the model is read
        lazily via an external tool that fails.
        If there is such an error, most other methods raise.

        :returns: The error message, or ``None`` if the model can be read.
        :raises Exception: If reading fails for other reasons than the model
            or the required tools, e.g., due to a bug.
        """
        return None

    def _get_validation_issues(self) -> list[tuple[int, str]]:
        """Validate this model.

        Like :meth:`is_valid`, but with the messages.

        :returns: The issues as (logging level, message) tuples.
            The model is valid if there is no issue with level
            :data:`logging.ERROR` or higher.
            If the model cannot be read, this is the only issue, see
            :meth:`_get_read_error`.
        """
        if (error := self._get_read_error()) is not None:
            return [(logging.ERROR, error)]
        return (
            [] if self.is_valid() else [(logging.ERROR, "Model is invalid.")]
        )

    @abc.abstractmethod
    def is_state_variable(self, id_: str) -> bool:
        """Check whether the given ID corresponds to a model state variable"""
        ...

    def _get_entity(self, id_: str) -> EntityInfo | None:
        """Get the description of the model entity with the given ID.

        :param id_: The entity's ID in the model.
        :returns: The entity description, or ``None`` if the model has no
            such entity.
        :raises NotImplementedError: If the model type does not support
            entity classification yet.
        """
        return next(iter(self._iter_entities([id_])), None)

    def _get_model_entity_checker(self) -> Callable[[str], bool]:
        """Get a function that checks whether an ID is a model entity ID.

        Equivalent to :meth:`has_entity_with_id`, but possibly faster for
        checking many IDs. The model must not be changed while the returned
        function is used.
        """
        return self.has_entity_with_id

    def _iter_entities(
        self, ids: Iterable[str] | None = None
    ) -> Iterator[EntityInfo]:
        """Iterate over the entities of the model.

        Private for now; the interface may still change.

        :param ids: Only include the entities with these IDs.
            IDs that are not model entities are ignored.
            By default, all entities are included.
        :returns: Iterator over entity descriptions.
        :raises NotImplementedError: If the model type does not support
            entity classification yet.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement `_iter_entities`."
        )


def model_factory(
    filepath_or_buffer: Any,
    model_language: str,
    model_id: str | None = None,
    base_path: str | Path | None = None,
) -> Model:
    """Create a PEtab model instance from the given model

    :param filepath_or_buffer: Path/URL of the model.
        Absolute or relative to `base_path` if given.
    :param base_path: Base path for relative paths in the model file.
    :param model_language: PEtab model language ID for the given model
    :param model_id: PEtab model ID for the given model
    :returns: A :py:class:`Model` instance representing the given model
    """
    from . import (
        MODEL_TYPE_BNGL,
        MODEL_TYPE_PYSB,
        MODEL_TYPE_SBML,
        known_model_types,
    )

    if model_language == MODEL_TYPE_SBML:
        from .sbml_model import SbmlModel

        return SbmlModel.from_file(
            filepath_or_buffer, model_id=model_id, base_path=base_path
        )

    if model_language == MODEL_TYPE_PYSB:
        from .pysb_model import PySBModel

        return PySBModel.from_file(
            filepath_or_buffer, model_id=model_id, base_path=base_path
        )

    if model_language == MODEL_TYPE_BNGL:
        from .bngl_model import BnglModel

        return BnglModel.from_file(
            filepath_or_buffer, model_id=model_id, base_path=base_path
        )

    if model_language in known_model_types:
        raise NotImplementedError(
            f"Unsupported model format: {model_language}"
        )

    raise ValueError(f"Unknown model format: {model_language}")
