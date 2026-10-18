"""Handle LLM application logic, including writing results to a file."""

import json
from pathlib import Path
from time import sleep
from typing import Any

from .cli import logger
from .generators import from_prompt_to_func, from_prompt_to_params
from .model import Model, create_codec, load_model
from .models import DataStore, FuncDef, PromptInput
from .token_codec import TokenCodec


def _write_into(results: list[dict[str, Any]], output_file: str) -> None:
    """Writes the given results into the specified output file."""
    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output:
            json.dump(results, output, indent=2, ensure_ascii=False)
    except OSError as error:
        raise OSError(f"Failed to write results to {output_file!r}") from error


def _load_model() -> Model:
    """Loads and returns the Small_LLM_Model instance."""
    return load_model()


def _validate_json(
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
            not isinstance(parameter, (int, float))
            or isinstance(parameter, bool)
        ):
            raise ValueError(f"Parameter {name} must be a number")
    return value


def _model_on_job(
    model: Model,
    codec: TokenCodec,
    promptObject: PromptInput,
    func_defs: list[FuncDef],
) -> dict[str, Any]:
    """Generate and validate a function call.

    The generated call corresponds to one natural-language prompt.
    """
    logger.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    logger.info("Processing prompt: %s", promptObject.prompt)
    logger.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    try:
        gen_func_name = from_prompt_to_func(
            model, codec, promptObject, func_defs
        )
    except RuntimeError as error:
        logger.error("Function selection failed: %s", error)
        return {}
    logger.info("Generated function name =====> %s <=====", gen_func_name)
    generated_func = next(
        (item for item in func_defs if item.name == gen_func_name),
        None,
    )
    if generated_func is None:
        logger.error("Generated function not found: %s", gen_func_name)
        return {}
    try:
        generated_parameters = from_prompt_to_params(
            model, codec, promptObject, generated_func
        )
    except (RuntimeError, ValueError) as error:
        logger.error("Parameter generation failed: %s", error)
        return {}
    logger.debug("Generated parameters: %s", generated_parameters)

    value = {
        "prompt": promptObject.prompt,
        "name": generated_func.name,
        "parameters": generated_parameters,
    }

    try:
        to_return = _validate_json(value, promptObject.prompt, func_defs)
        logger.debug("-------------------------------------")
    except ValueError as e:
        logger.error("Validation failed: %s", e)
        return {}
    return to_return


def _super_intelligence_on_job(
    model: Model, codec: TokenCodec, programDB: DataStore
) -> list[dict[str, Any]]:
    """Generate function calls for all prompts in the data store."""
    results = []

    for promptInput in programDB.inputs:
        result = _model_on_job(
            model, codec, promptInput, programDB.function_definitions
        )
        if result:
            results.append(result)
            logger.debug(
                "Successfully generated for prompt: %s", promptInput.prompt
            )
            logger.debug("Generated function call: %s", result)
        else:
            logger.error(
                "Failed to generate function call for prompt:" " %s",
                promptInput.prompt,
            )
        sleep(2)
    return results


def _run_application(programDB: DataStore) -> int:
    """Runs the LLM application using the provided DataStore."""
    try:
        model = _load_model()
        codec = create_codec(model)
        logger.debug("Model is loaded")
        results = _super_intelligence_on_job(model, codec, programDB)
        logger.debug(
            f"{len(results)} result{'s' if len(results) != 1 else ''} found"
        )
        output_file = programDB.arguments.output
        _write_into(results, output_file)
        logger.info(
            f"{len(results)} result{'s' if len(results) != 1 else ''} written"
            f" into the {output_file}"
        )
        if len(results) != len(programDB.inputs):
            logger.warning(
                "%d prompts are missed (out of %d)",
                len(programDB.inputs) - len(results),
                len(programDB.inputs),
            )
        return 0
    except Exception:
        logger.exception("Application failed")
        return 1
