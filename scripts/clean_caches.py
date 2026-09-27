"""Remove generated Python cache directories from the project."""

from pathlib import Path
import shutil


CACHE_DIRECTORIES = {"__pycache__", ".mypy_cache", ".pytest_cache"}


def main() -> None:
    """Remove all known Python cache directories below the project root."""
    project_root = Path(__file__).resolve().parent.parent
    removed_count = 0

    for path in project_root.rglob("*"):
        if path.is_dir() and path.name in CACHE_DIRECTORIES:
            shutil.rmtree(path)
            removed_count += 1

    suffix = "y" if removed_count == 1 else "ies"
    print(f"Removed {removed_count} cache director{suffix}.")


if __name__ == "__main__":
    main()
