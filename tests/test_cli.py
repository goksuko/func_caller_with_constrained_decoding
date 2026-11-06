"""Tests for the application command-line interface."""

import re

from src import parse_arguments


def test_parse_arguments_uses_default_paths() -> None:
    """Verify that argument defaults point to the project data files."""
    arguments = parse_arguments([])

    assert (
        arguments.functions_definition
        == "data/input/functions_definition.json"
    )
    assert arguments.input == "data/input/function_calling_tests.json"
    assert re.fullmatch(
        r"data/output/function_calls_\d{8}_\d{6}\.json",
        arguments.output,
    )


def test_parse_arguments_accepts_custom_paths() -> None:
    """Verify that custom paths are accepted for all input and output files."""
    arguments = parse_arguments(
        [
            "--functions_definition",
            "definitions.json",
            "--input",
            "tests.json",
            "--output",
            "calls.json",
        ]
    )

    assert arguments.functions_definition == "definitions.json"
    assert arguments.input == "tests.json"
    assert arguments.output == "calls.json"
