"""Enable running the application with ``python -m src``."""

from argparse import Namespace
from collections.abc import Sequence
from time import sleep

from .cli import parse_args_and_load_inputs
from .llm import _run_application
from .models import DataStore


def main(args: Sequence[str] | None = None) -> int:
    """Run the main function from the CLI module."""
    programDB = DataStore(
        arguments=Namespace(),
        inputs=[],
        function_definitions=[],
    )
    if parse_args_and_load_inputs(programDB, args):
        return 1
    try:
        sleep(2)
    except KeyboardInterrupt:
        return 130
    return _run_application(programDB)


if __name__ == "__main__":
    raise SystemExit(main())
