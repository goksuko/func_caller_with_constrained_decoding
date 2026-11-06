"""Validated input models for the application."""

from argparse import Namespace
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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


class PromptInput(BaseModel):
    """Describe one natural-language function-calling prompt."""

    model_config = ConfigDict(strict=True)
    prompt: str


class PromptDef(BaseModel):
    """Describe a prompt definition."""

    model_config = ConfigDict(strict=True)
    prompt: str
    function: FuncDef
    parameters: dict[str, Any] = Field(default_factory=dict)


class DataStore(BaseModel):
    """Represent the data of the application."""

    model_config = ConfigDict(strict=True, arbitrary_types_allowed=True)
    arguments: Namespace = Field(default_factory=Namespace)
    inputs: list[PromptInput] = Field(default_factory=list)
    function_definitions: list[FuncDef] = Field(default_factory=list)
    prompts: list[PromptDef] = Field(default_factory=list)
