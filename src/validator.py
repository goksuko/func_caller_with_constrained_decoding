"""Validate generated function-call objects against input definitions."""

from typing import Any

from .models import FuncDef


def validate_function_call(
    value: dict[str, Any],
    prompt: str,
    function_definitions: list[FuncDef],
) -> dict[str, Any]:
    """Validate and return one generated function call."""
    if set(value) != {"prompt", "name", "parameters"}:
        raise ValueError("Generated object has an invalid set of keys")
    if value["prompt"] != prompt or not isinstance(value["prompt"], str):
        raise ValueError("Generated prompt does not match the input prompt")
    if not isinstance(value["name"], str):
        raise ValueError("Generated function name must be a string")
    if not value["name"]:
        raise ValueError("Generated function name cannot be empty")
    if not isinstance(value["parameters"], dict):
        raise ValueError("Generated parameters must be a dictionary")
    if not value["parameters"]:
        raise ValueError("Generated parameters cannot be empty")

    definition = next(
        (item for item in function_definitions if item.name == value["name"]),
        None,
    )
    if definition is None:
        raise ValueError("Generated function or parameters are invalid")
    if set(value["parameters"]) != set(definition.parameters):
        raise ValueError("Generated parameters do not match the function")

    for name, attribute in definition.parameters.items():
        parameter = value["parameters"][name]
        if attribute.type == "string" and not isinstance(parameter, str):
            raise ValueError(f"Parameter {name} must be a string")
        if attribute.type == "number" and (
            not isinstance(parameter, (int, float))
            or isinstance(parameter, bool)
        ):
            raise ValueError(f"Parameter {name} must be a number")
    return value
