"""Tests for the application command-line interface."""

from src import main, parse_arguments


def test_parse_arguments_uses_default_paths() -> None:
    """Verify that argument defaults point to the project data files."""
    arguments = parse_arguments([])

    assert arguments.functions_definition == "data/input/functions_definition.json"
    assert arguments.input == "data/input/function_calling_tests.json"
    assert arguments.output == "data/output/function_calls.json"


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
