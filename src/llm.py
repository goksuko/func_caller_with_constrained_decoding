"""Handle LLM application logic, including writing results to a file."""

import json
from pathlib import Path
from typing import Any

from .cli import logger
from .models import DataStore, FuncDef, PromptInput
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
    promptObject: PromptInput,
    function_definitions: list[FuncDef],
) -> str:
    """Generate the function name from the prompt."""
    # Implement
    return function_definitions[0].name if function_definitions else ""


def from_prompt_to_params(
    model: Small_LLM_Model,
    promptObject: PromptInput,
    function: FuncDef,
) -> dict[str, Any]:
    """Generate the function parameters from the prompt."""
    # Implement
    return {}


def model_on_job(
    model: Small_LLM_Model,
    promptObject: PromptInput,
    func_defs: list[FuncDef],
) -> dict[str, Any]:
    """Generate and validate a function call.

    The generated call corresponds to one natural-language prompt.
    """
    logger.debug("Processing prompt: %s", promptObject.prompt)
    gen_func_name = from_prompt_to_func(
        model, promptObject, func_defs
    )
    logger.debug("Generated function name: %s", gen_func_name)
    generated_func = next(
        (item for item in func_defs if item.name == gen_func_name),
        None,
    )
    if generated_func is None:
        logger.error("Generated function not found: %s", gen_func_name)
        return {}
    generated_parameters = from_prompt_to_params(
        model, promptObject, generated_func
    )
    logger.debug("Generated parameters: %s", generated_parameters)

    value = {
        "prompt": promptObject.prompt,
        "name": generated_func.name,
        "parameters": generated_parameters,
    }

    try:
        to_return = validate_json(
            value, promptObject.prompt, func_defs)
        logger.debug("-------------------------------------")
    except ValueError as e:
        logger.error("Validation failed: %s", e)
        return {}
    return to_return


def super_intelligence_on_job(
        model: Small_LLM_Model, programDB: DataStore) -> list[dict[str, Any]]:
    """Generate function calls for all prompts in the data store."""
    results = []

    for promptInput in programDB.inputs:
        result = model_on_job(
            model, promptInput, programDB.function_definitions
        )
        if result:
            results.append(result)
            logger.debug(
                "Successfully generated for prompt: %s", promptInput.prompt)
            logger.debug("Generated function call: %s", result)
        else:
            logger.error(
                "Failed to generate function call for prompt:"
                " %s", promptInput.prompt)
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
        if len(results) != len(programDB.inputs):
            logger.warning(
                "%d prompts are missed (out of %d)",
                len(programDB.inputs) - len(results), len(programDB.inputs)
            )
        return 0
    except Exception:
        logger.exception("Application failed")
        return 1
