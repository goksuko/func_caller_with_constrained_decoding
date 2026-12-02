# Implementation Notes

These notes record the project setup history and commonly used development
commands.

## Project setup history

Initialize the project and create its environment:

```bash
uv init func_caller_with_constrained_decoding
cd func_caller_with_constrained_decoding
uv sync
```

`uv` creates and manages `.venv` when running `uv sync` or `uv add`, using the
Python version pinned in `.python-version`. There is no need to create a
virtual environment manually. The initial sync also creates `uv.lock`.

Add the project dependencies and development tools:

```bash
uv add pydantic
uv add --dev flake8
uv add --dev pre-commit
uv add numpy
```

Because flake8 does not read `pyproject.toml`, its settings were placed in
`.flake8`:

```ini
[flake8]
max-line-length = 100
exclude = .venv,.git,__pycache__
```

Pre-commit rules were added to `.pre-commit-config.yaml`; install the hook
with:

```bash
uv run pre-commit install
```

The repository was initially created and pushed with:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/goksuko/func_caller_with_constrained_decoding.git
git push -u origin main
```

## Common development commands

```bash
uv run python -m src
uv sync; uv run python -m src
make run
make run-offline
make help
make test
make lint
uv run src
uv run func-caller-with-constrained-decoding
uv run pre-commit install
uv run pre-commit run --all-files
uv run pre-commit run pydocstyle --all-files
```

## isort pre-commit hook

isort was added as a development dependency, then the pre-commit hook was
installed and run:

```bash
uv add --dev isort
uv run pre-commit install
uv run pre-commit run --all-files
```

The corresponding hook configuration is:

```yaml
- repo: https://github.com/pycqa/isort
  rev: 6.0.1
  hooks:
    - id: isort
      name: Sort imports with isort
```
