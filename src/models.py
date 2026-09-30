"""Validated input models for the application."""

from pydantic import BaseModel, ConfigDict


class Attribute(BaseModel):
    """Describe an attribute of a function parameter or return value."""

    model_config = ConfigDict(strict=True)

    type: str


class FuncDef(BaseModel):
    """Describe a callable function and its parameter definitions."""

    model_config = ConfigDict(strict=True)

    name: str
    description: str
    parameters: dict[str, Attribute]
    returns: Attribute


class InputFile(BaseModel):
    """Describe one natural-language function-calling prompt."""

    model_config = ConfigDict(strict=True)

    prompt: str
