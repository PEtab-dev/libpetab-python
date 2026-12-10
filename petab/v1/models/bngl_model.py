"""Deprecated: use :mod:`petab.v2.models.bngl_model`.

BNGL models are only supported with PEtab v2.
"""

import warnings

from ..._models import bngl_model as _impl
from ..._models.bngl_model import *
from ..._models.bngl_model import __all__  # noqa: F401

warnings.warn(
    "`petab.v1.models.bngl_model` is deprecated, BNGL models are only "
    "supported with PEtab v2. Use `petab.v2.models.bngl_model` instead.",
    DeprecationWarning,
    stacklevel=2,
)


def __getattr__(name):
    return getattr(_impl, name)
