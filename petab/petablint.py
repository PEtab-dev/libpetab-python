#!/usr/bin/env python3

"""Command line tool to check for correct format"""

import argparse
import logging
import sys
import typing

import pydantic
from colorama import Fore
from colorama import init as init_colorama
from jsonschema.exceptions import ValidationError as SchemaValidationError

import petab.v1 as petab
from petab.v1 import validate_yaml_semantics, validate_yaml_syntax
from petab.v1.C import FORMAT_VERSION
from petab.versions import get_major_version

logger = logging.getLogger(__name__)


class LintFormatter(logging.Formatter):
    """Custom log formatter"""

    formats: typing.ClassVar[dict[int, str]] = {
        logging.DEBUG: Fore.CYAN + "%(message)s",
        logging.INFO: Fore.GREEN + "%(message)s",
        logging.WARNING: Fore.YELLOW + "%(message)s",
        logging.ERROR: Fore.RED + "%(message)s",
    }

    def format(self, record):
        # pylint: disable=protected-access
        format_orig = self._style._fmt
        self._style._fmt = LintFormatter.formats.get(record.levelno, self._fmt)
        result = logging.Formatter.format(self, record)
        self._style._fmt = format_orig
        return result


def parse_cli_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Check if a PEtab problem adheres to the PEtab format."
    )

    # General options:
    parser.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        help="More verbose output",
    )
    parser.add_argument(
        "--fail-on-warnings",
        dest="fail_on_warnings",
        action="store_true",
        help="Exit with a non-zero status also if there are only warnings. "
        "Currently only supported for PEtab v2 problems; "
        "has no effect for PEtab v1.",
    )

    parser.add_argument(
        dest="yaml_file_name",
        help="PEtab YAML problem filename",
    )

    return parser.parse_args()


def main():
    """Run PEtab validator"""
    init_colorama(autoreset=True)
    ch = logging.StreamHandler()
    ch.setFormatter(LintFormatter())
    logging.basicConfig(level=logging.DEBUG, handlers=[ch])

    args = parse_cli_args()

    if args.verbose:
        ch.setLevel(logging.DEBUG)
    else:
        ch.setLevel(logging.WARNING)

    try:
        validate_yaml_syntax(args.yaml_file_name)
    except SchemaValidationError as e:
        path = ""
        if e.absolute_path:
            # construct a path to the error location inside the YAML file
            path = list(e.absolute_path)
            path = (
                f" at {path[0]}" + "".join(f"[{p!s}]" for p in path[1:]) + ": "
            )
        logger.error(
            "Provided YAML file does not adhere to the PEtab schema"
            f"{path}: {e.args[0]}"
        )
        sys.exit(1)
    except ValueError as e:
        logger.error(e)
        sys.exit(1)

    match get_major_version(args.yaml_file_name):
        case 1:
            validate_yaml_semantics(args.yaml_file_name)

            if petab.is_composite_problem(args.yaml_file_name):
                # TODO: further checking:
                #  https://github.com/ICB-DCM/PEtab/issues/191
                #  petab.CompositeProblem.from_yaml(args.yaml_file_name)
                return

            problem = petab.Problem.from_yaml(args.yaml_file_name)
            ret = petab.lint.lint_problem(problem)
            sys.exit(ret)
        case 2:
            from petab.v2.core import TableError
            from petab.v2.lint import (
                ValidationIssueSeverity,
                lint_problem,
            )

            fail_level = (
                ValidationIssueSeverity.WARNING
                if args.fail_on_warnings
                else ValidationIssueSeverity.ERROR
            )
            try:
                validation_issues = lint_problem(args.yaml_file_name)
                # Handle petab.v2.lint.ValidationTask issues
                validation_issues.log(logger=logger)
                if any(
                    issue.level >= fail_level for issue in validation_issues
                ):
                    sys.exit(1)
                logger.info("PEtab format check completed successfully.")
                sys.exit(0)
            except pydantic.ValidationError as e:
                # Handle Pydantic validation errors
                for err in e.errors():
                    loc = ", ".join(str(loc) for loc in err["loc"])
                    msg = err["msg"]
                    # TODO: include model info here once available
                    #  https://github.com/pydantic/pydantic/issues/7224
                    logger.error(f"Error in field(s) `{loc}`: {msg}")
                sys.exit(1)
            except TableError as e:
                logger.error(str(e))
                sys.exit(1)

        case _:
            logger.error(
                "The provided PEtab files are of unsupported version "
                f"or the `{FORMAT_VERSION}` field is missing in the yaml "
                "file."
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
