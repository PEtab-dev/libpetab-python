"""Deprecated: use :mod:`petab.v2.models.pysb_model`.

PySB models are only supported with PEtab v2.
"""

import warnings

from ..._models import pysb_model as _impl
from ..._models.pysb_model import *
from ..._models.pysb_model import __all__  # noqa: F401

warnings.warn(
    "`petab.v1.models.pysb_model` is deprecated, PySB models are only "
    "supported with PEtab v2. Use `petab.v2.models.pysb_model` instead.",
    DeprecationWarning,
    stacklevel=2,
)


def __getattr__(name):
    return getattr(_impl, name)
