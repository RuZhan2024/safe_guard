# Safe Guard v3

Pose-based fall detection: an ML pipeline that trains a fall detector from public datasets, and a web app that runs it on a live camera or recorded clips and alerts a caregiver. Only skeleton coordinates leave the browser; no video is stored.

This is a from-scratch rebuild. Plan and architecture: [docs/PLAN.md](docs/PLAN.md). Task breakdown: [docs/TASKS.md](docs/TASKS.md). Decisions: [docs/decisions/](docs/decisions/).

**Status:** release candidate `3.0.0-rc.1`: training pipeline, model bundle, API and web app work end to end. The replay acceptance target is not met yet (19/24 clips; see [docs/experiments.md](docs/experiments.md) and the model card in `models/`).

## Repository layout

```
packages/core   safe_guard_core: numpy-only runtime shared by the pipeline and the API
packages/ml     safe_guard_ml: data, pose extraction, training, evaluation, export (`sg-ml` CLI)
apps/api        safe_guard_api: FastAPI service
apps/web        Vite + React + TypeScript web app
configs/        dataset, split and experiment configs
models/         promoted model bundles
docs/           plan, tasks, architecture, ADRs
```

## Prerequisites

- Python 3.10+ to run `tasks.py` (uv then installs Python 3.12 for the project)
- [uv](https://docs.astral.sh/uv/) (installed automatically by `python tasks.py setup` if missing)
- Node.js 24 LTS and npm (22 also works)

## Quick start

The same commands work in PowerShell, macOS and Linux. `tasks.py` uses only the standard library, so any Python 3.10+ can run it, even before the project environment exists:

```bash
python tasks.py setup    # installs uv if missing, creates .venv (Python 3.12), installs web packages, runs checks
python tasks.py check    # lint, type-check and unit tests (the same as CI)
python tasks.py api      # API on http://127.0.0.1:8000 (second terminal)
python tasks.py dev      # web app on http://localhost:5173, log in as admin@example.com / admin
```

Production image, deployment, model promotion and secrets: [docs/runbook.md](docs/runbook.md).

Run `python tasks.py --help` to list every task; add `--dry-run` to see the commands without running them.

## Configuration

Copy `.env.example` to `.env` and adjust. All settings are documented in that file.

## Data

Raw datasets are not part of the repository. Put them under `data/raw/` (git-ignored); the expected layout per dataset is described in `configs/datasets/` (added in M1).
