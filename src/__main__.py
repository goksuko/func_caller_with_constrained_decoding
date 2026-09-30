"""Enable running the application with ``python -m src``."""

from argparse import Namespace
from collections.abc import Sequence

from .cli import parse_args_and_load_inputs
from .models import DataStore


def main(args: Sequence[str] | None = None) -> int:
    """Run the main function from the CLI module."""
    programDB = DataStore(
        arguments=Namespace(),
        inputs=[],
        function_definitions=[],
    )
    return parse_args_and_load_inputs(programDB, args)


if __name__ == "__main__":
    raise SystemExit(main())
