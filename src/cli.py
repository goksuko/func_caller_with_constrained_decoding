"""Command-line interface for constrained function calling."""

import argparse
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .logging_config import LOG_LEVELS, _configure_logging
from .models import DataStore
from .parser import load_function_definitions, load_inputs

logger = logging.getLogger(__name__)


def _print_welcome_message(arguments: argparse.Namespace) -> None:
    """Print a welcome message with the parsed arguments."""
    print("=========================================================")
    print("Welcome to the world of constrained decoding!")
    print("=========================================================")
    logger.info(f"Function definitions @ {arguments.functions_definition}")
    logger.info(f"Input                @ {arguments.input}")
    logger.info(f"Output               @ {arguments.output}")
    logger.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")


def parse_arguments(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the application.

    Args:
        args: Optional command-line arguments. If omitted, arguments are read
            from ``sys.argv``.

    Returns:
        The parsed function-definition, input, and output paths.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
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
        default=f"data/output/function_calls_{timestamp}.json",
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


def parse_args_and_load_inputs(
    programDB: DataStore, args: Sequence[str] | None = None
) -> int:
    """Run the application."""
    _configure_logging("INFO")
    try:
        arguments = parse_arguments(args)
        _configure_logging(arguments.logging_level)
        logger.debug("Logging configured at %s level", arguments.logging_level)
        _print_welcome_message(arguments)
        function_definitions = load_function_definitions(
            Path(arguments.functions_definition)
        )
        logger.debug(
            "Loaded function definitions from %s",
            arguments.functions_definition,
        )
        inputs = load_inputs(Path(arguments.input))
        logger.debug("Loaded inputs from %s", arguments.input)
        logger.info(
            "Loaded < %d > function definitions and < %d > input prompts",
            len(function_definitions),
            len(inputs),
        )
        logger.info("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        programDB.arguments = arguments
        programDB.function_definitions = function_definitions
        programDB.inputs = inputs
        return 0
    except Exception as error:
        logger.error("Failed to initialize: %s", error)
        return 1
