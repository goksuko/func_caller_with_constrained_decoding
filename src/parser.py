"""Load and validate application JSON input files."""

from pathlib import Path

from pydantic import TypeAdapter

from .models import FuncDef, PromptInput


def load_function_definitions(path: Path) -> list[FuncDef]:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to a JSON array of function definitions.

    Returns:
        Validated function definitions.

    Raises:
        FileNotFoundError: If the input file does not exist.
        OSError: If the file cannot be read.
        ValueError: If the JSON content does not match the expected schema.
    """
    return TypeAdapter(list[FuncDef]).validate_json(path.read_bytes())


def load_inputs(path: Path) -> list[PromptInput]:
    """Load and validate function-calling prompts from a JSON file.

    Args:
        path: Path to a JSON array of prompts.

    Returns:
        Validated function-calling prompts.

    Raises:
        FileNotFoundError: If the input file does not exist.
        OSError: If the file cannot be read.
        ValueError: If the JSON content does not match the expected schema.
    """
    return TypeAdapter(list[PromptInput]).validate_json(path.read_bytes())
