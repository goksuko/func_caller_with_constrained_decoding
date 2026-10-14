"""Generate function selections and parameter values from prompts."""

import json
from typing import Any, Optional

from llm_sdk import Small_LLM_Model

from .cli import logger
from .models import FuncDef, PromptInput

MAX_STEPS = 10  # Default maximum number of steps for token generation.
TOP_TOKEN_COUNT = 5  # Number of top token candidates to consider at each step.
NUMBER_CHARS = frozenset(
    "-0123456789.\n"
)  # Characters allowed in a numeric argument.


def from_prompt_to_func(
    model: Small_LLM_Model,
    promptObject: PromptInput,
    function_definitions: list[FuncDef],
) -> str:
    """Return the function name that is most useful for the prompt.

    The name is built token by token. Each token proposed by the LLM is
    only accepted if it keeps the partial name a valid prefix of at
    least one real function name (constrained decoding).

    Args:
        model: The LLM model used to generate the function name.
        promptObject: The input prompt containing the user's query.
        function_definitions: Available function definitions to choose from.

    Returns:
        The name of the selected function.

    Raises:
        RuntimeError: If the LLM cannot produce a valid continuation,
            or no function is selected within ``max_steps``.
    """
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
        f'To resolve the prompt, "{promptObject.prompt}".'
    )

    progress = ""
    for step in range(MAX_STEPS):
        # Restrict candidates to tokens that preserve at least one valid
        # function name; otherwise the model may suggest ordinary prose.
        candidate_tokens = _predict_token_candidates(
            model, prompt_message, progress, function_names
        )
        logger.info("================= Step %d =================", step + 1)
        logger.info("Progress so far: %s", progress)
        logger.info("Candidate tokens: %s", candidate_tokens)

        for token in candidate_tokens:
            # An empty token is treated as "end of generation": accept
            # the name built so far only if it is a complete function
            # name (e.g. "add" when "add_all" also exists).
            if token == "":
                if progress in function_names:
                    return progress
                continue

            candidate = progress + token
            matches = [
                name for name in function_names if name.startswith(candidate)
            ]

            if not matches:
                continue  # Invalid token, try the next suggestion.

            if len(matches) == 1:
                return matches[0]

            # Several functions still match: accept the token and narrow
            # the candidates before asking for the next one.
            progress = candidate
            function_names = matches
            break
        else:
            # No suggested token was valid: fail loudly instead of
            # looping forever with the same state.
            raise RuntimeError(
                f'LLM produced no valid continuation after "{progress}". '
                f"Candidates: {function_names}"
            )

    raise RuntimeError(
        f"No function selected within {MAX_STEPS} steps "
        f'(progress: "{progress}").'
    )


def _predict_token_candidates(
    model: Small_LLM_Model,
    prompt_message: str,
    previous_tokens: str,
    valid_prefixes: list[str] | None = None,
) -> list[str]:
    """Return likely next tokens, optionally restricted to valid prefixes.

    When ``valid_prefixes`` is provided, a token is returned only if
    appending it to ``previous_tokens`` can still produce one of the allowed
    function names. This turns the model's next-token probabilities into a
    constrained choice instead of accepting arbitrary natural-language text.
    """
    # The model needs the prompt and generated prefix as token IDs.
    logger.debug(
        "Predicting token candidates for: %s", prompt_message + previous_tokens
    )
    encoded_ids = model.encode(prompt_message + previous_tokens).tolist()
    input_ids = encoded_ids[0]
    # Logits are scores for every possible next token in the vocabulary.
    logits = model.get_logits_from_input_ids(input_ids)
    # Rank every token by score. Filtering only the first few scores could
    # discard all valid function-name continuations.
    token_ids = sorted(
        range(len(logits)),
        key=logits.__getitem__,
        reverse=True,
    )

    candidates: list[str] = []
    for token_id in token_ids:
        # Convert token IDs back to text so the caller can test each candidate.
        token = model.decode([token_id])
        if valid_prefixes is not None:
            # Tokenizers often include a leading space before a new word.
            # Function names begin at the current position, so that space
            # must not prevent the first token from matching a valid name.
            if not previous_tokens:
                token = token.lstrip()
            # Reject tokens that would make every allowed function impossible.
            if not any(
                name.startswith(previous_tokens + token)
                for name in valid_prefixes
            ):
                continue
        # Different token IDs can decode to the same text; keep each once.
        if token not in candidates:
            candidates.append(token)
        # The caller needs only a small ranked set after filtering.
        if len(candidates) == TOP_TOKEN_COUNT:
            break
    return candidates


def from_prompt_to_params(
    model: Small_LLM_Model,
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
                model, promptObject.prompt, function, context
            )
        elif spec.type == "number":
            output[param_name] = _generate_int_parameter(
                model, promptObject.prompt, function, context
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
    """True if text can still grow into a valid number."""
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
    model: Small_LLM_Model,
    prompt_message: str,
    function: FuncDef,
    previous_gen: str,
) -> float:
    """Generate a numeric parameter one token at a time."""
    prompt = _parameter_prompt(prompt_message, function)
    progress = ""
    candidate = ""
    for step in range(MAX_STEPS):
        logger.info("================= Step %d =================", step + 1)
        logger.info("Progress so far: %s", progress)
        logger.info("Candidate tokens: %s", candidate)
        for token in _predict_token_candidates(
            model, prompt, previous_gen + progress
        ):
            if token == "":
                value = _to_float(progress)
                if value is not None:
                    return value

            candidate = progress + token
            if "\n" in candidate:
                value = _to_float(candidate.split("\n", 1)[0])
                if value is not None:
                    return value
                progress = ""
                break
            if _is_number_prefix(candidate):
                progress = candidate
                break
        else:
            raise RuntimeError(
                f"LLM produced no valid number token after {progress!r}"
            )

    raise RuntimeError(
        f"No number generated within {MAX_STEPS} steps ({progress!r})"
    )


def _generate_str_parameter(
    model: Small_LLM_Model,
    prompt_message: str,
    function: FuncDef,
    previous_gen: str,
) -> str:
    """Generate a string parameter one token at a time."""
    prompt = _parameter_prompt(prompt_message, function)
    progress = ""
    candidate = ""
    for step in range(MAX_STEPS):
        logger.info("================= Step %d =================", step + 1)
        logger.info("Progress so far: %s", progress)
        logger.info("Candidate tokens: %s", candidate)
        for token in _predict_token_candidates(
            model, prompt, previous_gen + progress
        ):
            if token == "":
                return progress

            candidate = progress + token
            if "\n" in candidate:
                return candidate.split("\n", 1)[0]
            progress = candidate
            break
        else:
            raise RuntimeError(
                f"LLM produced no valid string token after {progress!r}"
            )

    raise RuntimeError(
        f"No string generated within {MAX_STEPS} steps ({progress!r})"
    )
