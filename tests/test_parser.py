"""Tests for JSON input parsing and validation."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.parser import load_function_definitions, load_inputs


def test_load_function_definitions(tmp_path: Path) -> None:
    """Load and validate function definitions from JSON."""
    path = tmp_path / "functions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "fn_add",
                    "description": "Add numbers.",
                    "parameters": {"a": {"type": "number"}},
                    "returns": {"type": "number"},
                }
            ]
        ),
        encoding="utf-8",
    )

    definitions = load_function_definitions(path)

    assert definitions[0].name == "fn_add"


def test_load_inputs_rejects_invalid_json_shape(tmp_path: Path) -> None:
    """Reject input entries that do not contain a prompt string."""
    path = tmp_path / "inputs.json"
    path.write_text(
        json.dumps([{"message": "missing prompt"}]),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_inputs(path)


def test_load_function_definitions_accepts_underscore_parameter_name(
    tmp_path: Path,
) -> None:
    """Accept parameter names used by the authoritative input schema."""
    path = tmp_path / "functions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "fn_invalid",
                    "description": "Invalid parameter name.",
                    "parameters": {"source_name": {"type": "string"}},
                    "returns": {"type": "string"},
                }
            ]
        ),
        encoding="utf-8",
    )

    definitions = load_function_definitions(path)

    assert "source_name" in definitions[0].parameters
