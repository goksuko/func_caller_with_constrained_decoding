"""Command-line interface for constrained function calling."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .logging_config import LOG_LEVELS, configure_logging
from .parser import load_function_definitions, load_inputs

logger = logging.getLogger(__name__)


def print_welcome_message(arguments: argparse.Namespace) -> None:
    """Print a welcome message with the parsed arguments."""
    logger.info(
        "Welcome to world of constrained decoding!"
        f"\nFunction definitions: {arguments.functions_definition}"
        f"\nInput: {arguments.input}"
        f"\nOutput: {arguments.output}"
    )


def parse_arguments(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the application.

    Args:
        args: Optional command-line arguments. If omitted, arguments are read
            from ``sys.argv``.

    Returns:
        The parsed function-definition, input, and output paths.
    """
    parser = argparse.ArgumentParser(
        description="Run constrained function calling tests."
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the function-calling tests JSON file.",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
        help="Path where generated function calls will be written.",
    )
    parser.add_argument(
        "--logging-level",
        "--log-level",
        dest="logging_level",
        choices=tuple(LOG_LEVELS),
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> int:
    """Run the application."""
    configure_logging("INFO")
    try:
        arguments = parse_arguments(args)
        configure_logging(arguments.logging_level)
        logger.debug("Logging configured at %s level", arguments.logging_level)
        print_welcome_message(arguments)
        function_definitions = load_function_definitions(
            Path(arguments.functions_definition)
        )
        inputs = load_inputs(Path(arguments.input))
        logger.info(
            "Loaded %d function definitions and %d input prompts",
            len(function_definitions),
            len(inputs),
        )
        return 0
    except Exception as error:
        logger.error("Failed to initialize: %s", error)
        return 1
