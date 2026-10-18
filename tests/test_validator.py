"""Tests for generated function-call validation."""

import pytest

from src.models import Attribute, FuncDef
from src.validator import validate_function_call


@pytest.fixture
def function_definition() -> FuncDef:
    """Return a function definition with string and numeric parameters."""
    return FuncDef(
        name="fn_add",
        description="Add a value with a label.",
        parameters={
            "label": Attribute(type="string"),
            "amount": Attribute(type="number"),
        },
        returns=Attribute(type="number"),
    )


def _valid_value() -> dict[str, object]:
    return {
        "prompt": "add five",
        "name": "fn_add",
        "parameters": {"label": "five", "amount": 5},
    }


def test_validate_function_call_accepts_valid_value(
    function_definition: FuncDef,
) -> None:
    """Accept a function call matching its definition."""
    value = _valid_value()

    assert validate_function_call(
        value,
        "add five",
        [function_definition],
    ) == value


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update({"extra": True}), "invalid set of keys"),
        (lambda value: value.update({"prompt": "other"}), "prompt"),
        (lambda value: value.update({"name": 42}), "name must be a string"),
        (lambda value: value.update({"name": ""}), "name cannot be empty"),
        (
            lambda value: value.update({"parameters": []}),
            "parameters must be a dictionary",
        ),
        (
            lambda value: value.update({"parameters": {}}),
            "parameters cannot be empty",
        ),
        (
            lambda value: value.update({"name": "unknown"}),
            "function or parameters are invalid",
        ),
        (
            lambda value: value["parameters"].pop("amount"),
            "parameters do not match",
        ),
        (
            lambda value: value["parameters"].update({"amount": "five"}),
            "amount must be a number",
        ),
        (
            lambda value: value["parameters"].update({"label": 5}),
            "label must be a string",
        ),
    ],
)
def test_validate_function_call_rejects_invalid_value(
    function_definition: FuncDef,
    mutation: object,
    message: str,
) -> None:
    """Reject malformed calls with an explicit validation error."""
    value = _valid_value()
    mutation(value)  # type: ignore[operator]

    with pytest.raises(ValueError, match=message):
        validate_function_call(
            value,
            "add five",
            [function_definition],
        )
