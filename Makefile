.PHONY: help sync hooks lint fmt typecheck test deps docstrings check

help:  ## Show the targets
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/\t/'

sync:  ## Install the locked environment (run `uv sync` once to create uv.lock)
	uv sync --locked

hooks:  ## Install the git hooks with prek
	uv run prek install -c config/pre-commit.yaml --install-hooks --hook-type pre-commit --hook-type commit-msg --hook-type pre-push

lint:  ## Ruff check and format check
	uv run ruff check . --no-fix
	uv run ruff format --check .

fmt:  ## Fix what ruff can fix
	uv run ruff check . --fix
	uv run ruff format .

typecheck:  ## Type check with ty
	uv run ty check

test:  ## Run the tests with coverage
	uv run pytest

deps:  ## Unused and missing dependencies
	uv run deptry .

docstrings:  ## Docstring coverage and Google sections (files of config/docstring-baseline.txt are exempt)
	uv run python scripts/check_docstrings.py --fail-under 90 $$(git ls-files 'bayes/*.py' 'application/*.py' 'scripts/*.py' | grep -vxFf config/docstring-baseline.txt)

check: lint typecheck deps docstrings test  ## Everything CI runs
