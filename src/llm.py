"""Handle LLM application logic, including writing results to a file."""

import json
from pathlib import Path
from time import sleep
from typing import Any

from .cli import logger
from .generators import from_prompt_to_func, from_prompt_to_params
from .logging_config import BLUE
from .model import Model, create_codec, load_model
from .models import DataStore, FuncDef, PromptInput
from .token_codec import TokenCodec
from .validator import validate_function_call


def _write_into(results: list[dict[str, Any]], output_file: str) -> None:
    """Write the given results into the specified output file."""
    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as output:
            json.dump(results, output, indent=2, ensure_ascii=False)
    except OSError as error:
        raise OSError(f"Failed to write results to {output_file!r}") from error


def _load_model() -> Model:
    """Load and return the Small_LLM_Model instance."""
    return load_model()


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
    logger.info(
        "Processing prompt: %s",
        promptObject.prompt,
        extra={"log_color": BLUE},
    )
    logger.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    try:
        gen_func_name = from_prompt_to_func(
            model, codec, promptObject, func_defs
        )
    except (RuntimeError, ValueError) as error:
        logger.error("Function selection failed: %s", error)
        return {}
    logger.info(
        "Generated function name =====> %s <=====",
        gen_func_name,
        extra={"log_color": BLUE},
    )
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
    logger.info(
        "Generated parameters: %s",
        generated_parameters,
        extra={"log_color": BLUE},
    )

    value = {
        "prompt": promptObject.prompt,
        "name": generated_func.name,
        "parameters": generated_parameters,
    }

    try:
        to_return = validate_function_call(
            value,
            promptObject.prompt,
            func_defs,
        )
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
        try:
            result = _model_on_job(
                model, codec, promptInput, programDB.function_definitions
            )
        except Exception:
            logger.exception(
                "Unexpected error while processing prompt: %s",
                promptInput.prompt,
            )
            result = {}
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
    """Run the LLM application using the provided DataStore."""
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
    except KeyboardInterrupt:
        logger.error("Interrupted by user")
        return 130
    except Exception:
        logger.exception("Application failed")
        return 1
