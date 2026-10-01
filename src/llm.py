"""Handle LLM application logic, including writing results to a file."""

from pathlib import Path

from .cli import logger
from .models import DataStore


def write_into(results: list, output_file: str) -> None:
    """Writes the given results into the specified output file."""
    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            f.write("\n".join(map(str, results)))

    except Exception as e:
        raise Exception("Failed to write into the output file") from e


def run_application(programDB: DataStore) -> int:
    """Runs the LLM application using the provided DataStore."""
    try:
        # model = load_model()
        logger.debug("Model is loaded")
        # results = super_intelligence_on_job()
        results: list = []
        logger.debug(
            f"{len(results)} result{'s' if len(results) != 1 else ''} found")
        output_file = programDB.arguments.output
        write_into(results, output_file)
        logger.info(
            f"{len(results)} result{'s' if len(results) != 1 else ''} written"
            " into the {output_file}")
        return 0
    except Exception as e:
        print(f"An error occurred: {e}")
        return 1
