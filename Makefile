# Safe Guard v3 task runner.
# Works with GNU make on Linux/macOS and on Windows from Git Bash.
# Every target is a thin wrapper around uv / npm so it can also be run by hand.

WEB := apps/web
NPM := npm --prefix $(WEB)

.DEFAULT_GOAL := help
.PHONY: help setup setup-py setup-web lock dev lint fmt typecheck test test-py test-web \
        check build pipeline-smoke e2e clean

help: ## List available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

# ----------------------------------------------------------------------------- setup
setup: setup-py setup-web ## Install all Python and web dependencies

setup-py: ## Create .venv (Python 3.12) and install the workspace
	uv sync --all-packages

setup-web: ## Install web dependencies (npm ci when a lock file exists)
	@if [ -f $(WEB)/package-lock.json ]; then $(NPM) ci; else $(NPM) install; fi

lock: ## Refresh uv.lock and package-lock.json
	uv lock
	$(NPM) install --package-lock-only

# ----------------------------------------------------------------------------- develop
dev: ## Run the web dev server (the API target is added in M4)
	$(NPM) run dev

# ----------------------------------------------------------------------------- quality
lint: ## Lint Python (ruff) and web (eslint, prettier)
	uv run ruff check .
	uv run ruff format --check .
	$(NPM) run lint
	$(NPM) run format:check

fmt: ## Auto-format Python and web code
	uv run ruff check --fix .
	uv run ruff format .
	$(NPM) run format

typecheck: ## Type-check Python (pyright) and web (tsc)
	uv run pyright
	$(NPM) run typecheck

test: test-py test-web ## Run all unit tests

test-py:
	uv run pytest

test-web:
	$(NPM) test

check: lint typecheck test ## Everything CI runs

build: ## Production build of the web app
	$(NPM) run build

# ----------------------------------------------------------------------------- later milestones
pipeline-smoke: ## End-to-end ML pipeline on the synthetic fixture dataset (M2-16)
	@echo "pipeline-smoke is added in M2 (task M2-16)"; exit 1

e2e: ## Playwright replay test (M5-11)
	@echo "e2e is added in M5 (task M5-11)"; exit 1

clean: ## Remove caches and build output (keeps .venv, node_modules, data, runs)
	rm -rf .pytest_cache .ruff_cache $(WEB)/dist $(WEB)/coverage
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
