"""PEtab problems consisting of multiple models"""

import os
import warnings

import pandas as pd

from . import parameters, problem, yaml
from .C import *

__all__ = ["CompositeProblem"]

_DEPRECATION_MESSAGE = (
    "`petab.v1.CompositeProblem` is deprecated and will be removed in a "
    "future version. Combine the problems into a single PEtab problem, or "
    "use PEtab v2, which supports multiple models."
)


class CompositeProblem:
    """Representation of a PEtab problem consisting of multiple models

    .. deprecated:: 0.12.0
       PEtab v1 problems with multiple models are not supported by libpetab
       (e.g., they can't be validated). Combine them into a single PEtab
       problem, or use PEtab v2, which supports multiple models.

    Attributes:
        problems:
            List of :py:class:`petab.v1.Problem` s
        parameter_df:
            PEtab parameter DataFrame
    """

    def __init__(
        self,
        parameter_df: pd.DataFrame = None,
        problems: list[problem.Problem] | None = None,
    ):
        """Constructor

        Arguments:
            parameter_df:
                see CompositeProblem.parameter_df
            problems:
                see CompositeProblem.problems
        """
        warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        self._init(parameter_df=parameter_df, problems=problems)

    def _init(
        self,
        parameter_df: pd.DataFrame | None,
        problems: list[problem.Problem] | None,
    ):
        """Initialize without the deprecation warning."""
        self.problems: list[problem.Problem] = problems
        self.parameter_df: pd.DataFrame = parameter_df

    @staticmethod
    def from_yaml(yaml_config: dict | str) -> "CompositeProblem":
        """Create from YAML file

        Factory method to create a CompositeProblem instance from a PEtab
        YAML config file

        Arguments:
            yaml_config: PEtab configuration as dictionary or YAML file name
        """
        # warn here, so that the warning is attributed to the caller
        warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)

        if isinstance(yaml_config, str):
            path_prefix = os.path.dirname(yaml_config)
            yaml_config = yaml.load_yaml(yaml_config)
        else:
            path_prefix = ""

        parameter_df = parameters.get_parameter_df(
            os.path.join(path_prefix, yaml_config[PARAMETER_FILE])
        )

        problems = []
        for problem_config in yaml_config[PROBLEMS]:
            yaml.assert_single_condition_and_sbml_file(problem_config)

            # don't set parameter file if we have multiple models
            cur_problem = problem.Problem.from_files(
                sbml_file=os.path.join(
                    path_prefix, problem_config[SBML_FILES][0]
                ),
                measurement_file=[
                    os.path.join(path_prefix, f)
                    for f in problem_config[MEASUREMENT_FILES]
                ],
                condition_file=os.path.join(
                    path_prefix, problem_config[CONDITION_FILES][0]
                ),
                visualization_files=[
                    os.path.join(path_prefix, f)
                    for f in problem_config[VISUALIZATION_FILES]
                ],
                observable_files=[
                    os.path.join(path_prefix, f)
                    for f in problem_config[OBSERVABLE_FILES]
                ],
            )
            problems.append(cur_problem)

        # avoid a second deprecation warning from __init__
        composite_problem = CompositeProblem.__new__(CompositeProblem)
        composite_problem._init(parameter_df=parameter_df, problems=problems)
        return composite_problem
