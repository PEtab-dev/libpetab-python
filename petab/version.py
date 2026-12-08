"""PEtab library version"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("petab")
except PackageNotFoundError:
    # not installed, e.g., source tree on `sys.path`
    __version__ = "0+unknown"
