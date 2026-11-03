# Safe Guard v3

Pose-based fall detection: an ML pipeline that trains a fall detector from public datasets, and a web app that runs it on a live camera or recorded clips and alerts a caregiver. Only skeleton coordinates leave the browser; no video is stored.

This is a from-scratch rebuild. Plan and architecture: [docs/PLAN.md](docs/PLAN.md). Task breakdown: [docs/TASKS.md](docs/TASKS.md). Decisions: [docs/decisions/](docs/decisions/).

**Status:** M0 (foundation) in progress.

## Repository layout

```
packages/core   safe_guard_core: numpy-only runtime shared by the pipeline and the API
packages/ml     safe_guard_ml: data, pose extraction, training, evaluation, export (`sg-ml` CLI)
apps/api        safe_guard_api: FastAPI service
apps/web        Vite + React + TypeScript web app
configs/        dataset, split and experiment configs
models/         promoted model bundles (Git LFS)
docs/           plan, tasks, architecture, ADRs
```

## Prerequisites

- [uv](https://docs.astral.sh/uv/) 0.5 or newer (installs Python 3.12 for you)
- Node.js 22 and npm
- GNU make (on Windows use Git Bash, which ships with Git for Windows)
- Git LFS

## Quick start

```bash
make setup      # .venv with Python 3.12 + all packages, and web dependencies
make check      # lint, type-check and unit tests (the same as CI)
make dev        # web dev server on http://localhost:5173
```

Run `make help` to list every target.

On Windows without make, the equivalent commands are:

```powershell
uv sync --all-packages
npm --prefix apps/web install
uv run ruff check . ; uv run pyright ; uv run pytest
npm --prefix apps/web run lint ; npm --prefix apps/web run typecheck ; npm --prefix apps/web test
```

## Configuration

Copy `.env.example` to `.env` and adjust. All settings are documented in that file.

## Data

Raw datasets are not part of the repository. Put them under `data/raw/` (git-ignored); the expected layout per dataset is described in `configs/datasets/` (added in M1).
