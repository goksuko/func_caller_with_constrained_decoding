
"""Constrained function-calling application package."""

from .cli import parse_args_and_load_inputs, parse_arguments

main = parse_args_and_load_inputs

__all__ = ["main", "parse_args_and_load_inputs", "parse_arguments"]
