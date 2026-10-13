## How I initiated the project?

```bash
uv init func_caller_with_constrained_decoding
cd func_caller_with_constrained_decoding
```

This created pyproject.toml, a src/ (or flat) layout, README.md, and a .python-version file.

```bash
uv sync
```

`uv` creates/manages .venv automatically the first time when we run `uv sync` or `uv add`, using the Python version pinned in .python-version. No need to manually run `python -m venv`.

This created uv.lock.

```bash
uv add pydantic
uv add --dev flake8
```

This updated pyproject.toml (dependencies and [dependency-groups] dev), regenerated uv.lock, and installed into .venv.

Because flake8 doesn't read pyproject.toml, I added a .flake8 file with settings.

```bash
[flake8]
max-line-length = 100
exclude = .venv,.git,__pycache__
```

Also added a pre-commit hook by:

```bash
uv add --dev pre-commit
```

and added rules to .pre-commit-config.yaml file. Later installed the hook by:

```bash
uv run pre-commit install
```

Later, I added this directory to git:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/goksuko/func_caller_with_constrained_decoding.git
git push -u origin main
```

I found out that I need to add numpy. Solution:

```bash
uv add numpy
```

## Commands I used

```bash
uv run python -m src
uv sync; uv run python -m src
make run
uv run src
uv run func-caller-with-constrained-decoding
uv run pre-commit install
uv run pre-commit run --all-files
```

## I added isort in the prehook by the commands below

```bash
uv add --dev isort
uv run pre-commit install
uv run pre-commit run --all-files
```

#### added inside .pre-commit-config.yaml

```bash
  - repo: https://github.com/pycqa/isort
    rev: 6.0.1
    hooks:
      - id: isort
        name: Sort imports with isort
```

##### and then run

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files
```