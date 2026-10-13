
"""Constrained function-calling application package."""

from argparse import Namespace
from collections.abc import Sequence

from .cli import parse_args_and_load_inputs, parse_arguments
from .llm import _run_application
from .models import DataStore


def main(args: Sequence[str] | None = None) -> int:
    """Parse arguments, load inputs, and run the application."""
    program_db = DataStore(
        arguments=Namespace(),
        inputs=[],
        function_definitions=[],
    )
    if parse_args_and_load_inputs(program_db, args):
        return 1
    return _run_application(program_db)


__all__ = ["main", "parse_args_and_load_inputs", "parse_arguments"]
