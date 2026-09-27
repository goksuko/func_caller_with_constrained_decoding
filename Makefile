SRCS_DIR = src
UV_PY = uv run python

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

LLM_CACHE = ~/goinfre/.llm_cache

ifeq ($(OS),Windows_NT)
define print_blue
	@powershell -NoProfile -Command "Write-Host '$(1)' -ForegroundColor Blue"
endef
define print_yellow
	@powershell -NoProfile -Command "Write-Host '$(1)' -ForegroundColor Yellow"
endef
else
define print_blue
	@printf '\033[0;34m%s\033[0m\n' "$(1)"
endef
define print_yellow
	@printf '\033[0;33m%s\033[0m\n' "$(1)"
endef
endif

install:
	$(call print_blue,Installing dependencies)
	uv sync

run:
	$(call print_blue,Running the application)
	$(UV_PY) -m src

debug:
	$(call print_blue,Running the application in debug mode)
	$(UV_PY) -m pdb -m src

cache:
	$(call print_blue,Clearing LLM cache)
	rm -rf $(LLM_CACHE)

pre-commit:
	$(call print_blue,Running pre-commit hooks)
	uv run mypy $(SRCS_DIR)
	uv run flake8 $(SRCS_DIR)
	uv run autopep8 --recursive --in-place --aggressive $(SRCS_DIR)
	uv run pre-commit validate-config

clean:
	$(call print_yellow,Cleaning up)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf __pycache__ .mypy_cache .pytest_cache

fclean: clean
	rm -rf .venv

lint:
	$(call print_blue,Linting the code)
	$(UV_PY) -m flake8 $(SRCS_DIR)
	$(UV_PY) -m mypy $(SRCS_DIR) $(MYPY_FLAGS)

lint-strict:
	$(call print_blue,Linting the code in strict mode)
	$(UV_PY) -m flake8 $(SRCS_DIR)
	$(UV_PY) -m mypy $(SRCS_DIR) --strict

all: install run	

re: fclean all
	$(call print_blue,Rebuild complete)

.PHONY: all clean fclean re install run debug lint lint-strict cache pre-commit