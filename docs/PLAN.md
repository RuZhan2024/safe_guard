# Safe Guard v3: Project Plan

Status: draft for review · 2026-11-03 · Branch: `rebuild/v3` (fresh history)

Safe Guard v3 is a new, from-scratch build of a pose-based fall detection system: an ML pipeline that turns raw fall datasets into a deployable model, plus a web product that runs that model on a live camera or recorded clips and alerts a caregiver.

Nothing is carried over from v2 except:
- the raw datasets on disk (`data/raw/CAUCAFall`, `data/raw/LE2i`, `data/raw/MUVIM`, all git-ignored);
- the 24 self-recorded replay clips (corridor/kitchen, fall/ADL), reused as an **external test set**;
- the lessons in section 2.

The v2 code stays on `main` and its branches for reference only. v3 code does not import from it.

---

## 1. Product scope

**Must have (v3.0)**
1. **ML pipeline:** dataset ingest, pose extraction, labels, grouped splits, training, calibration, alert-policy fitting, evaluation, export. One CLI, reproducible runs.
2. **Model bundle:** a single versioned folder that is the only contract between ML and the product.
3. **Live monitoring:** the browser camera runs pose estimation; the backend scores the stream and shows the status in real time.
4. **Replay monitoring:** the same pipeline on bundled or uploaded clips.
5. **Events:** each detected fall is stored with a skeleton clip (never video); a caregiver can review it and mark it confirmed or false alarm.
6. **Notifications:** Telegram alert to a caregiver, deduplicated, never blocking inference.
7. **Settings:** caregivers, notification toggle, sensitivity preset.
8. **Deployment:** one-command local run; cloud deploy (Render or similar).

**Later / optional**
- A second architecture (ST-GCN) as a comparison model.
- Multi-camera or multi-resident support.
- SMS/phone escalation.
- On-device (in-browser) inference.

**Out of scope**
- Storing or uploading raw video.
- Clinical validation claims.

---

## 2. Lessons from v2 that shape this design

| v2 problem | v3 rule |
|---|---|
| Alert logic written in about six places; app and evaluation could disagree | **One** `AlertPolicy` implementation, used by evaluation and the API |
| Thresholds in several files that disagreed (0.41/0.32 vs 0.50/0.40) | Thresholds live only in the model bundle, written by the pipeline |
| Pose source in training vs browser not guaranteed identical | The **same** MediaPipe PoseLandmarker model file in training extraction and in the browser; its hash is stored in the bundle |
| Operating point fitted on 5 fall events | Policy is fitted on the full validation split with event-level metrics; test is reported once |
| Backend reimplemented model loading and features | Shared `safe_guard_core` package; API serves ONNX with no torch dependency |
| Monitor request split over about 15 modules | One streaming pipeline object per session |
| Report, figures and audit tooling mixed into the product repo | Product repo contains product and pipeline only |

---

## 3. Architecture

```
                         ┌──────────────── ML (offline) ─────────────────┐
 data/raw ─► ingest ─► extract poses ─► split ─► train ─► calibrate ─► fit policy ─► evaluate ─► export
                │            │                                                                  │
                └── clip index (labels in seconds)                                    models/<bundle>/
                                                                                       model.onnx
                                                                                       bundle.yaml
                         ┌──────────────── Product (online) ─────────────┘
 Browser                                    API
 camera / clip ─► PoseLandmarker ─► WS frames ─► SessionPipeline ─────────► status over WS
                 (Web Worker)                    buffer → resample → features
                                                 → ONNX → AlertPolicy
                                                 └─► Event (DB) ─► outbox ─► Telegram
```

Key decisions:
- **Server-side windowing.** The browser sends per-frame poses (33 landmarks, timestamps) over a WebSocket; the server owns resampling, windowing, inference and policy. One implementation, easy to test, small payloads (about 4 KB/s).
- **ONNX Runtime in the API.** Training uses PyTorch; the API image only needs `numpy` + `onnxruntime`, so it stays small and starts fast.
- **`safe_guard_core` is numpy-only** and shared by the pipeline and the API: skeleton schema, preprocessing, features, `AlertPolicy`, bundle loading, ONNX runner.
- **Model bundle** (`models/<name>-<version>/`): `model.onnx`, `bundle.yaml` (input spec, preprocessing, pose-model hash, temperature, policy parameters, sensitivity presets, metrics, data/code provenance), `MODEL_CARD.md`.
- **Privacy by design:** only skeleton coordinates leave the browser; events store skeleton clips.

---

## 4. Repository layout

```
.
├── packages/
│   ├── core/               safe_guard_core (numpy only)
│   │   └── src/safe_guard_core/
│   │       skeleton.py     landmark schema, joint subsets, normalisation
│   │       preprocess.py   gap filling, resampling to fixed Hz, smoothing
│   │       features.py     window → model input
│   │       policy.py       AlertPolicy (EMA, k-of-n, hysteresis, cooldown)
│   │       bundle.py       ModelBundle load/validate (pydantic)
│   │       runtime.py      OnnxModel, StreamScorer
│   └── ml/                 safe_guard_ml (torch, mediapipe)
│       └── src/safe_guard_ml/
│           datasets/       caucafall.py, le2i.py, muvim.py → ClipIndex
│           extract.py      PoseLandmarker (video mode) → poses/*.npz
│           splits.py       grouped by subject/scene, seeded
│           data.py         torch Dataset building windows on the fly
│           models/         tcn.py (baseline), stgcn.py (later)
│           train.py, calibrate.py, fit_policy.py, evaluate.py, export.py
│           cli.py          `sg-ml <stage> --config configs/experiments/x.yaml`
├── apps/
│   ├── api/                safe_guard_api (FastAPI)
│   │   └── src/safe_guard_api/
│   │       main.py, settings.py
│   │       routes/         health, sessions (+ WS stream), events, settings, caregivers, model
│   │       monitoring/     SessionPipeline, session registry
│   │       db/             SQLAlchemy models, repositories, Alembic migrations
│   │       notify/         outbox worker, Telegram client
│   └── web/                Vite + React + TypeScript
│       └── src/
│           api/            generated types (openapi-typescript) + client
│           pose/           PoseLandmarker worker, drawing
│           monitor/        session state machine, live + replay sources
│           pages/          Dashboard, Monitor, Events, Settings
├── configs/
│   ├── datasets/           one YAML per dataset (paths, fps, label rules)
│   └── experiments/        training/eval configs
├── models/                 promoted bundles (plain git, < 20 MB each)
├── data/                   git-ignored: raw/, poses/, cache/
├── runs/                   git-ignored: one folder per run (config, metrics, checkpoints)
├── tests/e2e/              Playwright replay test
├── deploy/                 Dockerfile.api, Dockerfile.web, compose.yaml, render.yaml
├── docs/                   PLAN.md, architecture.md, decisions/ (ADRs), runbook.md
├── pyproject.toml          uv workspace (core, ml, api)
├── tasks.py                cross-platform task runner: setup, dev, lint, typecheck, test, check, build
└── .github/workflows/      ci.yml
```

---

## 5. Technology choices

| Area | Choice | Why |
|---|---|---|
| Python | 3.12, `uv` workspace, one lock file | Fast, reproducible, one source of dependencies |
| Quality | ruff (lint + format), pyright (strict in core/api), pytest | Standard, fast |
| Config | YAML + pydantic models | Validated configs, no magic |
| CLI | Typer | One `sg-ml` entry point for all stages |
| Pose | MediaPipe PoseLandmarker (`pose_landmarker_full.task`), Python tasks API and `@mediapipe/tasks-vision` | Same model in training and browser |
| Training | PyTorch, plain training loop | Small models; no framework lock-in |
| Tracking | Run folders (`runs/<date>-<name>/`) with config, git sha, data hash, metrics.json; optional MLflow later | Simple, inspectable |
| Serving | ONNX Runtime | No torch in the API image |
| API | FastAPI, pydantic v2, pydantic-settings | Typed contract, OpenAPI for the frontend |
| DB | SQLAlchemy 2 + Alembic; SQLite locally, Postgres in the cloud | One code path, real migrations |
| Background work | Outbox table + in-process worker | Notifications never block inference; restart-safe |
| Frontend | Vite, React 19, TypeScript strict, TanStack Router + Query, CSS modules | Maintained, simple static deploy |
| Frontend tests | Vitest, Playwright | Unit tests + one end-to-end replay test |
| CI | GitHub Actions: lint, typecheck, unit tests, ML smoke test, web build, e2e | Same versions as deploy |
| Large files | Bundles in plain git (under 1 MB); no Git LFS (ADR 0007, revised) | No extra tooling |

---

## 6. ML pipeline design

**Stage 1: Ingest.** Dataset adapters write a unified `ClipIndex` (JSON Lines, `data/index/clips.jsonl`): `clip_id, dataset, subject, scene, camera, path, fps, n_frames, falls=[(start_s, end_s)], activity`. Labels are in **seconds**, not frames, so resampling can't shift them. A `sg-ml report-data` command prints counts, durations, fall lengths and fps per dataset.

**Stage 2: Pose extraction.** PoseLandmarker in VIDEO mode → `data/poses/<clip_id>.npz` holding `t_ms`, `landmarks[T,33,3]`, `visibility[T,33]`, `presence[T]`. Cached by (video hash, pose-model hash). Runs in parallel; resumable.

**Stage 3: Splits.** Grouped by subject (CAUCAFall); stratified by clip for LE2i, which has no subject ids; seeded, stored in `configs/splits/*.yaml` and committed. A leakage test asserts no group appears in two splits.

**Stage 4: Windows (on the fly).** `preprocess` (gap filling, resample to a fixed rate, for example 25 Hz) and `features` (centre + scale normalisation, velocities, joint subset) from `safe_guard_core`, so they are exactly what the API runs. Window length and stride come from config (starting point: 2.0 s / 0.25 s). Window label = overlap with a fall interval above a threshold.

**Stage 5: Train.** TCN baseline. Augmentation: mirror, scale, small rotation, joint dropout, time warp, and landmark jitter matched to browser noise. Class-balanced sampling. Model selection on validation AUPRC.

**Stage 6: Calibrate.** Temperature scaling on validation.

**Stage 7: Fit policy.** Stream every validation clip through `StreamScorer` + `AlertPolicy` (the production code) and grid-search policy parameters. Objective, set in config: maximise event recall subject to false alerts per hour ≤ target, then minimise detection delay. Writes 2–3 sensitivity presets.

**Stage 8: Evaluate.** On test splits and the external replay set, report event recall, precision, false alerts per hour, median delay, and window AUPRC, per dataset plus a cross-dataset row (train CAUCAFall → test LE2i and the reverse). Output: `runs/<id>/report.md` and `metrics.json`.

**Stage 9: Export.** ONNX export with a parity test (torch vs ONNX, max |Δp| < 1e-5), write `bundle.yaml` and `MODEL_CARD.md`.

**Stage 10: Promote.** `sg-ml promote runs/<id>` copies the bundle to `models/` after checking the acceptance gates (section 8).

A tiny synthetic fixture dataset (a few generated clips) lets CI run the whole pipeline end to end in under a minute.

---

## 7. Product design

**API (`/api`)**
- `GET /health`, `GET /model` (bundle info, presets)
- `POST /sessions` → `{session_id}`; `WS /sessions/{id}/stream`: client sends `{t_ms, landmarks, visibility}` frames, server pushes `{state: normal|watch|fall, p, event_id?}`. `DELETE /sessions/{id}`.
- `GET /events`, `GET /events/{id}`, `GET /events/{id}/skeleton`, `PATCH /events/{id}` (review status)
- `GET/PUT /settings`, CRUD `/caregivers`, `POST /notifications/test`
- Alert behaviour is fixed to the bundle's `balanced` preset. The `sensitive` and `conservative` presets are recorded in the bundle for research and comparison, but ordinary users cannot switch them (as argued in the v2 report: safety behaviour should not be changed without validated guardrails).
- Auth: one admin login with a session cookie, so a public deploy isn't open (decision D1).

**SessionPipeline** (one object per session): ring buffer → `preprocess` → every stride: `features` → `OnnxModel` → `AlertPolicy.update()` → on a new event, persist the event + skeleton clip and enqueue a notification. Latency target: p95 < 50 ms per scoring step on a small CPU instance.

**Web**
- Monitor page with Live and Replay tabs; one state machine `idle → starting → running → stopping`, with source adapters (camera, video file) feeding a PoseLandmarker Web Worker, then the WS client.
- Event review with a skeleton player; dashboard with today's status and recent events; settings.

---

## 8. Acceptance gates (definition of done for v3.0)

Model (fixed before training starts, so results can't move the goalposts):
- CAUCAFall test: event recall ≥ 0.95. False alerts are reported as a count over all ADL test clips with the per-hour rate alongside (the ADL footage is too short for a reliable hourly rate; data-notes.md finding 2).
- External replay set (24 clips, scored per clip as in the v2 report): **≥ 23/24 correct with 0 missed falls, with the alert policy fitted on validation data only.** v2 reached 20/24 that way and 23/24 only after a motion gate tuned on these same clips; v3 must match the tuned result without tuning on the replay clips.
- Results reported with 95% Wilson intervals, and cross-dataset results reported whatever they are.

Product:
- Replay end-to-end test (Playwright) detects the fall clip and stays quiet on the ADL clip.
- p95 scoring latency < 50 ms; WS stream survives reconnect.
- Notification failure never affects inference (fault-injection test).
- CI green: lint, types, unit, ML smoke, build, e2e.

---

## 9. Milestones

Each milestone ends with green CI and a short demo note in `docs/`. The task-level breakdown (80 tasks with sizes, dependencies and done-when checks) is in [TASKS.md](TASKS.md).

| # | Milestone | Main deliverables | Done when |
|---|---|---|---|
| M0 | Foundation | uv workspace, packages skeleton, Vite app skeleton, task runner, CI, ADRs for D1–D8 | `python tasks.py setup` passes locally and CI is green |
| M1 | Data | Dataset adapters, ClipIndex, pose extraction, splits, data report | Poses extracted for CAUCAFall + LE2i; leakage test passes; data report reviewed |
| M2 | Core + baseline model | `safe_guard_core` (preprocess, features, policy), TCN training, calibration, policy fit, evaluation report | First full run with a test report; pipeline smoke test in CI |
| M3 | Bundle + runtime | ONNX export, bundle schema, `StreamScorer`, replay-set evaluation through the runtime | Replay gate met; torch/ONNX parity test passes |
| M4 | API | Sessions + WS, events, settings, caregivers, outbox + Telegram, migrations | Integration tests and latency benchmark pass |
| M5 | Web | Monitor (live + replay), events, dashboard, settings | Playwright replay test passes in CI |
| M6 | Ship | Docker images, compose, Render blueprint, runbook, README | Deployed instance passes the replay test |

Suggested order of work: M0 → M1 → M2 → M3 are sequential. M4 can start after M2 with a stub bundle, and M5 after M4's API contract is fixed.

---

## 10. Decisions to confirm

| ID | Decision | Proposed default |
|---|---|---|
| D1 | Authentication for the deployed app | Single admin login (cookie session) |
| D2 | Production database | Postgres on the host; SQLite locally and in tests |
| D3 | Datasets in scope | CAUCAFall + LE2i for training; MUVIM optional (restricted licence); URFD only if downloaded |
| D4 | Training hardware | Local GPU if available, otherwise CPU (TCN is small) |
| D5 | Deploy target | Render (API web service + static site + Postgres) |
| D6 | Model architectures | TCN in v3.0; ST-GCN as a later comparison |
| D7 | Large files | Bundles in plain git; replay clips decided with the e2e test |
| D8 | Window length / rate | 2.0 s at 25 Hz, stride 0.25 s, tuned in M2 |
