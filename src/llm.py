"""Handle LLM application logic, including writing results to a file."""

import json
from pathlib import Path
from typing import Any

from .cli import logger
from .models import DataStore
from .models import FuncDef
from llm_sdk import Small_LLM_Model


def write_into(results: list[dict[str, Any]], output_file: str) -> None:
    """Writes the given results into the specified output file."""
    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output:
            json.dump(results, output, indent=2, ensure_ascii=False)
    except OSError as error:
        raise OSError(
            f"Failed to write results to {output_file!r}"
        ) from error


def load_model() -> Small_LLM_Model:
    """Loads and returns the Small_LLM_Model instance."""
    try:
        return Small_LLM_Model(trust_remote_code=False)
    except Exception as error:
        raise RuntimeError("Failed to load the LLM model") from error


def translate_to_llm(model: Small_LLM_Model, prompt: str,
                     function_definitions: list[FuncDef]) -> str:
    """Build the model prompt for one natural-language request."""
    # implement
    return build_prompt(prompt, function_definitions)


def build_prompt(prompt: str, function_definitions: list[FuncDef]) -> str:
    """Build a prompt that constrains the model to the required JSON shape."""
    definitions = [
        {
            "name": definition.name,
            "description": definition.description,
            "parameters": {
                name: attribute.type
                for name, attribute in definition.parameters.items()
            },
        }
        for definition in function_definitions
    ]
    return (
        "Choose the function that fulfills the request. Return exactly one "
        "JSON object and no other text. The object must contain exactly these "
        "keys: prompt, name, parameters. Use the original request as prompt. "
        f"Available functions: {json.dumps(definitions)}\n"
        f"Request: {prompt}"
    )


def llm_json_to_valid_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model did not return a JSON object")


def validate_json(
    value: dict[str, Any],
    prompt: str,
    function_definitions: list[FuncDef],
) -> dict[str, Any]:
    """Validate and normalize one generated function call."""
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
    if definition is None or not isinstance(value["parameters"], dict):
        raise ValueError("Generated function or parameters are invalid")
    if set(value["parameters"]) != set(definition.parameters):
        raise ValueError("Generated parameters do not match the function")

    for name, attribute in definition.parameters.items():
        parameter = value["parameters"][name]
        if attribute.type == "string" and not isinstance(parameter, str):
            raise ValueError(f"Parameter {name} must be a string")
        if attribute.type == "number" and (
            not isinstance(parameter, (int, float)
                           ) or isinstance(parameter, bool)
        ):
            raise ValueError(f"Parameter {name} must be a number")
    return value


def from_prompt_to_func(
    model: Small_LLM_Model,
    prompt: str,
    function_definitions: list[FuncDef],
) -> dict[str, Any]:
    """Generate and validate a function call.

    The generated call corresponds to one natural-language prompt.
    """
    response = translate_to_llm(
        model, prompt, function_definitions)
    return validate_json(
        llm_json_to_valid_json(response), prompt, function_definitions
    )


def super_intelligence_on_job(
        model: Small_LLM_Model, programDB: DataStore) -> list[dict[str, Any]]:
    """Generate function calls for all prompts in the data store."""
    results = [
        from_prompt_to_func(
            model, item.prompt, programDB.function_definitions
        )
        for item in programDB.inputs
    ]
    return results


def run_application(programDB: DataStore) -> int:
    """Runs the LLM application using the provided DataStore."""
    try:
        model = load_model()
        logger.debug("Model is loaded")
        results = super_intelligence_on_job(model, programDB)
        logger.debug(
            f"{len(results)} result{'s' if len(results) != 1 else ''} found")
        output_file = programDB.arguments.output
        write_into(results, output_file)
        logger.info(
            f"{len(results)} result{'s' if len(results) != 1 else ''} written"
            f" into the {output_file}")
        return 0
    except Exception:
        logger.exception("Application failed")
        return 1
