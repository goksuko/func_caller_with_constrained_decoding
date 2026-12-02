"""Generate function selections and parameter values from prompts."""

import json
from typing import Any, Optional

from .cli import logger
from .decoder import (
    ConstrainedDecoder,
    DecoderSnapshot,
    DecoderState,
)
from .model import Model
from .models import FuncDef, PromptInput
from .token_codec import TokenCodec

MAX_STEPS = 10  # Default maximum number of steps for token generation.
TOP_TOKEN_COUNT = 5  # Number of top token candidates to consider at each step.
NUMBER_CHARS = frozenset(
    "-0123456789.\n"
)  # Characters allowed in a numeric argument.


def from_prompt_to_func(
    model: Model,
    codec: TokenCodec,
    promptObject: PromptInput,
    function_definitions: list[FuncDef],
) -> str:
    """Return the function name that is most useful for the prompt.

    The name is built token by token from the LLM's highest-ranked
    continuations. The completed name is validated against the available
    function definitions after generation.

    Args:
        model: The LLM model used to generate the function name.
        codec: The token codec used to encode and decode text.
        promptObject: The input prompt containing the user's query.
        function_definitions: Available function definitions to choose from.

    Returns:
        The name of the selected function.

    Raises:
        RuntimeError: If the LLM cannot produce a valid continuation,
            or no function is selected within ``max_steps``.
    """
    # Step 1: Give the model the available function choices and user request.
    function_options = [
        {"name": f.name, "parameters": f.parameters}
        for f in function_definitions
    ]
    function_names = [f.name for f in function_definitions]
    functions = json.dumps(function_options, default=str)
    logger.debug("Available functions: %s", functions)

    # Built once from the full list so the LLM's context stays
    # consistent while previous_tokens grows.
    prompt_message = (
        f"Here are the different functions available: {functions}. "
        f'To resolve the prompt, "{promptObject.prompt}". '
        "Respond with exactly one function name from the list and no "
        "explanation."
    )

    # Step 2: Start with no generated text and the decoder's initial state.
    progress = ""
    decoder = ConstrainedDecoder(codec, function_definitions)
    decoder_snapshot = decoder.initial_snapshot()
    for step in range(MAX_STEPS):
        logger.info("_____________ Step %d ________________", step + 1)
        logger.info("Progress so far: %s", progress)
        # Step 3: Score the next token, mask illegal continuations, and advance
        # the decoder using the highest-scoring legal token.
        token, decoder_snapshot = _next_constrained_token(
            model,
            codec,
            decoder,
            decoder_snapshot,
            prompt_message + progress,
        )
        progress += token
        logger.info("Selected constrained token: %r", token)

        # Step 4: Check the decoder state after every token. A completed name
        # needs its newline; PARAMETER_KEY signals that selection is finished.
        if decoder_snapshot.state == DecoderState.FUNCTION_TERMINATOR:
            continue
        if decoder_snapshot.state == DecoderState.PARAMETER_KEY:
            function = decoder_snapshot.selected_function
            if function is None:
                raise RuntimeError("Decoder completed without a function")
            return _validate_function_selection(function.name, function_names)

    # Step 5: If the token limit ran out, accept only an exact function name.
    return _validate_function_selection(progress, function_names)


def _next_constrained_token(
    model: Model,
    codec: TokenCodec,
    decoder: ConstrainedDecoder,
    snapshot: DecoderSnapshot,
    prompt: str,
) -> tuple[str, DecoderSnapshot]:
    """Select and consume the highest-scoring legal token."""
    # Encode the full context and get the model's next-token scores.
    input_ids = list(codec.encode(prompt))
    logits = model.get_logits_from_input_ids(input_ids)
    # Keep only legal continuations, then choose the best-scoring token.
    masked_logits = decoder.mask_logits(logits, snapshot)
    token_id = max(range(len(masked_logits)), key=masked_logits.__getitem__)
    # Decode the choice and update the immutable decoder snapshot.
    return codec.decode([token_id]), decoder.advance(snapshot, token_id)


def _validate_function_selection(
    selected_name: str,
    function_names: list[str],
) -> str:
    """Accept only an exact function name selected by the model."""
    if selected_name in function_names:
        return selected_name
    raise RuntimeError(
        f'LLM selected an unknown function "{selected_name}". '
        f"Available functions: {function_names}"
    )


def _predict_token_candidates(
    model: Model,
    codec: TokenCodec,
    prompt_message: str,
    previous_tokens: str,
) -> list[str]:
    """Return the model's top next-token candidates in ranked order."""
    # The model needs the prompt and generated prefix as token IDs.
    logger.info(
        "Predicting token candidates for: %s", prompt_message + previous_tokens
    )
    input_ids = list(codec.encode(prompt_message + previous_tokens))
    logger.info("Encoded input IDs: %s...", input_ids[:20])
    # Logits are scores for every possible next token in the vocabulary.
    logits = model.get_logits_from_input_ids(input_ids)
    logger.info("Logits: %s...", logits[:20])
    # Rank every token by score. Filtering only the first few scores could
    # discard all valid function-name continuations.
    token_ids = sorted(
        range(len(logits)),
        key=logits.__getitem__,
        reverse=True,
    )
    logger.info("Ranked token IDs by logit scores: %s...", token_ids[:20])

    candidates: list[str] = []
    for token_id in token_ids:
        # Convert token IDs back to text so the caller can test each candidate.
        token = codec.decode([token_id])
        # Different token IDs can decode to the same text; keep each once.
        if token not in candidates:
            candidates.append(token)
        # The caller needs only a small ranked set after filtering.
        if len(candidates) == TOP_TOKEN_COUNT:
            break
    logger.info("Final token candidates: %s....", candidates[:20])
    return candidates


def from_prompt_to_params(
    model: Model,
    codec: TokenCodec,
    promptObject: PromptInput,
    function: FuncDef,
) -> dict[str, Any]:
    """Generate the function parameters from the prompt."""
    output: dict[str, Any] = {}
    for param_name, spec in function.parameters.items():
        logger.info(
            "Generating parameter ______ %s=%s _____",
            param_name,
            spec.type,
        )

        context = "".join(
            f"{_escape_context(name)}={_escape_context(str(value))}\n"
            for name, value in output.items()
        )
        context += f"{_escape_context(param_name)}="

        if spec.type == "string":
            output[param_name] = _generate_str_parameter(
                model,
                codec,
                promptObject.prompt,
                function,
                param_name,
                context,
            )
        elif spec.type == "number":
            output[param_name] = _generate_int_parameter(
                model,
                codec,
                promptObject.prompt,
                function,
                param_name,
                context,
            )
        else:
            raise ValueError(
                f"Unsupported type {spec.type!r} for parameter {param_name!r}"
            )
        logger.info(
            "Generated parameter =====> %s=%r <=====",
            param_name,
            output[param_name],
        )

    logger.info("Generated all parameters: %s", output)
    return output


def _escape_context(text: str) -> str:
    """Escape characters that would break the 'name=value' line format.

    The backslash is escaped first so the escape sequences added for
    newlines and '=' cannot be confused with literal backslashes.
    """
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("=", "\\=")


def _to_float(text: str) -> Optional[float]:
    """Return text as a float, or None if it is not a valid number."""
    try:
        return float(text)
    except ValueError:
        return None


def _is_number_prefix(text: str) -> bool:
    """Return whether text can still grow into a valid number."""
    if not set(text) <= NUMBER_CHARS:
        return False
    if text.count(".") > 1 or text.count("-") > 1:
        return False
    if "-" in text and not text.startswith("-"):
        return False
    return True


def _parameter_prompt(prompt_message: str, function: FuncDef) -> str:
    return (
        f"To solve the prompt {prompt_message}, you will use the "
        f"following function: {function.name}. The function has the following "
        "parameters:\n"
        + "\n".join(
            f"- {name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        + "\n"
        "Provide each parameter. Keep it concise and don't add "
        "custom fields. In previous arguments, backslashes, newlines, "
        "and equals signs are escaped with a backslash."
    )


def _generate_int_parameter(
    model: Model,
    codec: TokenCodec,
    prompt_message: str,
    function: FuncDef,
    parameter_name: str,
    previous_gen: str,
) -> float:
    """Generate a numeric parameter one token at a time."""
    prompt = _parameter_prompt(prompt_message, function)
    progress = ""
    decoder = ConstrainedDecoder(codec, [function])
    snapshot = decoder.value_snapshot(function, parameter_name)
    for step in range(MAX_STEPS):
        logger.info("================= Step %d =================", step + 1)
        logger.info("Progress so far: %s", progress)
        token, snapshot = _next_constrained_token(
            model, codec, decoder, snapshot, prompt + previous_gen + progress
        )
        candidate = progress + token
        if "\n" in candidate:
            # Stop generation when a newline is encountered,
            # as it indicates the end of the parameter.
            value = _to_float(candidate.split("\n", 1)[0])
            if value is not None:
                return value
        else:
            progress = candidate

    raise RuntimeError(
        f"No number generated within {MAX_STEPS} steps ({progress!r})"
    )


def _generate_str_parameter(
    model: Model,
    codec: TokenCodec,
    prompt_message: str,
    function: FuncDef,
    parameter_name: str,
    previous_gen: str,
) -> str:
    """Generate a string parameter one token at a time."""
    prompt = _parameter_prompt(prompt_message, function)
    progress = ""
    decoder = ConstrainedDecoder(codec, [function])
    snapshot = decoder.value_snapshot(function, parameter_name)
    for step in range(MAX_STEPS):
        logger.info("================= Step %d =================", step + 1)
        logger.info("Progress so far: %s", progress)
        token, snapshot = _next_constrained_token(
            model, codec, decoder, snapshot, prompt + previous_gen + progress
        )
        candidate = progress + token
        if "\n" in candidate:
            return candidate.split("\n", 1)[0]
        progress = candidate

    raise RuntimeError(
        f"No string generated within {MAX_STEPS} steps ({progress!r})"
    )
