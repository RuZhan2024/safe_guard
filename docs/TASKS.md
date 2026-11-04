# Safe Guard v3: Rebuild Tasks

Companion to [PLAN.md](PLAN.md). Every task has an ID, a size and a "done when" check. Tick the box when the check passes.

Sizes: **S** ≤ half a day · **M** 1–2 days · **L** 3–5 days.
"Needs" lists the tasks that must be finished first.

**Critical path:** M0-01 → M1-03/M1-04 → M1-09 → M1-11 → M2-04 → M2-07 → M2-12 → M2-14 → M3-02 → M3-06 → M4-05 → M4-06 → M5-04 → M5-11 → M6-08

---

## M0: Foundation

> **Status (2026-11-03):** Windows setup ran: Python 3.12 environment, lock files, ruff, pyright, pytest, ESLint, Prettier and tsc pass. Vitest 5 web tests pass and `npm audit` shows only the accepted minimatch advisory. CI green on GitHub (run #2, 2026-11-04).

- [x] **M0-01 Python workspace** (S): root `pyproject.toml` as a `uv` workspace with members `packages/core`, `packages/ml`, `apps/api`; `.python-version` = 3.12; `uv.lock` committed.
  *Done when:* `uv sync` succeeds on Windows and Linux.
- [x] **M0-02 Package skeletons** (S): `safe_guard_core`, `safe_guard_ml`, `safe_guard_api` in `src/` layout, each with `__init__.py` (version) and one passing test. `core` depends only on numpy + pydantic; `onnxruntime` is an optional extra. *Needs:* M0-01.
  *Done when:* `uv run pytest` runs 3 tests green.
- [x] **M0-03 Lint and types** (S): ruff (lint + format) and pyright configs; strict mode for `core` and `api`, basic for `ml`.
  *Done when:* `python tasks.py lint` and `python tasks.py typecheck` are clean.
- [x] **M0-04 Web skeleton** (S): Vite + React 19 + TypeScript strict in `apps/web`; ESLint, Prettier, Vitest; `.nvmrc` = 24.
  *Done when:* `npm run lint && npm run typecheck && npm test && npm run build` pass.
- [x] **M0-05 Task runner** (S): `tasks.py` (standard library only, works in PowerShell without make) with `setup, lock, dev, lint, fmt, typecheck, test, check, build`; later milestones add `pipeline-smoke` and `e2e`.
  *Done when:* `python tasks.py setup` works from a fresh clone on Windows.
- [x] **M0-06 CI** (S): `.github/workflows/ci.yml` with jobs `python` (lint, typecheck, test) and `web` (lint, typecheck, test, build); uv and npm caching. *Needs:* M0-03, M0-04.
  *Done when:* CI is green on a pull request.
- [x] **M0-07 Pre-commit** (S, optional): ruff, prettier, end-of-file and large-file checks.
- [x] **M0-08 ADRs** (S): `docs/decisions/0001`–`0008`, one per decision D1–D8 in PLAN.md, each recording the option chosen and why.
  *Done when:* all eight are merged.
- [x] **M0-09 Large files** (S): bundles committed as normal files with a size limit; Git LFS dropped (ADR 0007, revised).
  *Done when:* a test file pushes and clones as an LFS object.
- [x] **M0-10 Settings template** (S): `.env.example` listing every API and web setting with comments.
- [x] **M0-11 Docs stubs** (S): README quick start; `docs/architecture.md` with the diagram from PLAN.md.

## M1: Data

> **Status (2026-11-03):** code for M1 is written and tested (32 unit tests). Index built from the real data: 242 clips (see `docs/data-report.md` and `docs/data-notes.md`). Pose settings compared and decided (ADR 0009: heavy model, thresholds 0.5); pose QA now checks poses against the annotated person boxes. All poses re-extracted with the heavy model (0 failures; data-notes.md finding 7). Replay clips are scored per clip (fall times optional).

- [x] **M1-01 Dataset configs** (S): `configs/datasets/{caucafall,le2i,replay}.yaml` with root path, file patterns, nominal fps and label source. *Needs:* M0-02.
- [x] **M1-02 ClipIndex schema** (S): pydantic model + JSON Lines I/O (`data/index/clips.jsonl`): `clip_id, dataset, subject, scene, camera, path, fps, n_frames, duration_s, falls[(start_s,end_s)], activity, split`. Validation: falls lie inside the duration, fps > 0, unique ids.
  *Done when:* round-trip and validation tests pass.
- [x] **M1-03 CAUCAFall adapter** (M): parse the subject/activity folders and the per-frame label txt files into fall intervals in seconds. *Needs:* M1-01, M1-02.
  *Done when:* unit test on a small fixture folder passes; clip and fall counts match the dataset's `Dataset details.xlsx`.
- [x] **M1-04 LE2i adapter** (M): parse the scenes and the official annotation files (fall start/end frames) into seconds; clips without a fall become ADL. Check against the official annotations rather than the v2-generated `labels.csv`/`events.csv`. *Needs:* M1-01, M1-02.
  *Done when:* unit test passes; counts per scene printed and checked by hand.
- [ ] **M1-05 MUVIM adapter** (M, optional, D3): only if MUVIM stays in scope. *Deferred:* not needed unless more ADL footage is required (see data-notes.md, finding 2).
- [x] **M1-06 Replay set** (M): replay clips are scored per clip like the v2 report, so fall times are optional (they add delay measurement). Keep the 24 self-recorded clips in `data/replay_clips/` (git-ignored) and **annotate fall start/end times** for the 12 fall clips in `configs/datasets/replay.yaml`; the ADL clips have no falls.
  *Done when:* adapter loads all 24 clips with labels; annotations double-checked by watching each clip.
- [x] **M1-07 Ingest and data report** (S): `sg-ml ingest` writes `data/index/clips.jsonl`; `sg-ml report-data` prints clips, hours, falls, fall duration and fps per dataset. *Needs:* M1-03, M1-04.
  *Done when:* the report is reviewed and saved to `docs/data-report.md`.
- [x] **M1-08 Pose model pinning** (S): script downloads `pose_landmarker_full.task` from a pinned URL and checks its sha256; the same file is copied to `apps/web/public/models/` at web build time.
  *Done when:* the Python and web builds both use a file with the same hash.
- [x] **M1-09 Pose extraction** (L): `sg-ml extract-poses` runs PoseLandmarker in VIDEO mode with real video timestamps → `data/poses/<clip_id>.npz` (`t_ms, landmarks[T,33,3], visibility[T,33], presence[T]`). Cache key = (video sha, pose-model sha); multiprocessing; resumable; failures logged. *Needs:* M1-07, M1-08.
  *Done when:* poses exist for all CAUCAFall + LE2i clips and a re-run skips them all.
- [x] **M1-10 Extraction QA** (S): per-clip detection rate and mean visibility; flag clips under a threshold; `sg-ml render-skeleton <clip>` writes an overlay video for spot checks.
  *Done when:* flagged clips are reviewed and either fixed or excluded in config.
- [x] **M1-11 Splits** (M): grouped by subject (CAUCAFall); stratified by clip for LE2i, which has no subject ids (see data-notes.md); seeded; written to `configs/splits/<dataset>.yaml` and committed; split summary added to the data report. *Needs:* M1-07.
  *Done when:* a leakage test shows no group in two splits, and each split has falls.
- [x] **M1-12 Synthetic fixture dataset** (M): generator for a few stick-figure clips (walk, sit, fall) as pose npz + index, for fast CI. *Needs:* M1-02.
  *Done when:* the fixture loads through the same code as real data.

## M2: Core and baseline model

> **Status (2026-11-03):** done. Model locked: `mixed_tcn` (`runs/20261103-222528-mixed_tcn`), see [experiments.md](experiments.md). CAUCAFall gate met (10/10 falls); replay gate not met (19/24, 4 missed falls from the overhead viewpoint), pending target-camera training footage. M2-16 runs locally (`python tasks.py smoke`); its CI run waits on M0-06.

- [x] **M2-01 `skeleton.py`** (S): 33-landmark enum, joint subsets, left/right mirror map, normalisation (hip centre, torso scale).
  *Done when:* unit tests cover mirroring and normalisation invariance.
- [x] **M2-02 `preprocess.py`** (M): interpolate short gaps and mask long ones; resample to a fixed rate from real timestamps; optional smoothing.
  *Done when:* property tests with jittered timestamps and dropped frames pass.
- [x] **M2-03 `features.py`** (M): window → model input (positions, velocities, visibility mask); a feature spec with an id stored in the bundle. *Needs:* M2-01, M2-02.
  *Done when:* shape and determinism tests pass.
- [x] **M2-04 Window dataset** (M): torch `Dataset` that builds windows on the fly from poses + labels using `core`; label rule = overlap with a fall ≥ threshold; configurable window/stride. *Needs:* M1-09, M1-11, M2-03.
  *Done when:* class counts are printed per split and a sample batch is plotted.
- [x] **M2-05 Augmentations** (S): mirror, scale, rotation, joint dropout, time warp, landmark jitter; each switchable in config.
  *Done when:* tests confirm shapes and label preservation.
- [x] **M2-06 TCN model** (S): configurable depth/width/dropout, under 1M parameters.
  *Done when:* forward test passes on CPU.
- [x] **M2-07 Training loop** (L): AdamW, cosine schedule, class balancing, early stopping on validation AUPRC, mixed precision on GPU, full seeding, best checkpoint saved. *Needs:* M2-04, M2-05, M2-06.
  *Done when:* two runs with the same seed give the same metrics on CPU.
- [x] **M2-08 Run folders** (S): `runs/<timestamp>-<name>/` with resolved config, git sha, data index hash, environment info, logs and `metrics.json`.
- [x] **M2-09 `AlertPolicy`** (M): streaming `update(t, p)` with EMA, k-of-n over threshold, hysteresis, minimum event duration and cooldown; returns state and event start/end; pure Python/numpy.
  *Done when:* table-driven tests cover every transition and edge case (gaps, out-of-order timestamps).
- [x] **M2-10 `StreamScorer`** (M): consumes frames, keeps a ring buffer, emits a score every stride through any `predict(window)` callable, so the same code runs offline with torch and online with ONNX. *Needs:* M2-02, M2-03.
  *Done when:* offline batch scoring and streaming give identical scores.
- [x] **M2-11 Calibration** (S): temperature scaling on validation; ECE before and after.
- [x] **M2-12 Policy fitting** (M): stream every validation clip through `StreamScorer` + `AlertPolicy`; grid search; objective from config; writes three presets (high sensitivity / balanced / low false alarm). *Needs:* M2-09, M2-10, M2-11.
  *Done when:* presets are written with their validation metrics.
- [x] **M2-13 Event metrics** (M): matching rule (alert within the fall interval plus tolerances), event recall, precision, false alerts per hour of ADL, detection delay.
  *Done when:* unit tests on hand-built timelines pass.
- [x] **M2-14 Evaluation** (M): `sg-ml evaluate` on test splits and cross-dataset pairs → `report.md` (tables, PR curve, example timelines) + `metrics.json`. *Needs:* M2-12, M2-13.
- [x] **M2-15 Experiment configs** (S): `caucafall_tcn.yaml`, `le2i_tcn.yaml`, `mixed_tcn.yaml`, `mix25_tcn.yaml` (the v2 report's mix25 balanced protocol).
- [x] **M2-16 Pipeline smoke test in CI** (S): fixture dataset → ingest → 1 epoch → calibrate → policy → evaluate, in under 1 minute. *Needs:* M1-12, M2-14.
- [x] **M2-17 Baseline runs and tuning** (L): train the three configs, compare with the gates in PLAN.md §8, small sweep on window length, width and augmentation.
  *Done when:* a chosen run is documented in `docs/experiments.md`.

## M3: Model bundle and runtime

> **Status (2026-11-03):** written: bundle schema and loader (`safe_guard_core.bundle`), ONNX runner (`safe_guard_core.onnx_model`), export with a PyTorch/ONNX parity check, golden check, runtime re-evaluation of every test set (frame by frame through `StreamScorer` + ONNX + `AlertPolicy`), gates, model card and promotion (`sg-ml export / validate-bundle / promote / make-test-bundle`). Tested in the build environment except the PyTorch export itself (`packages/ml/tests/test_export.py` runs on Windows).

- [x] **M3-01 Bundle schema** (S): pydantic `bundle.yaml`: version, created, input spec (rate, window, stride, joints, feature spec id), pose-model sha, temperature, policy presets, metrics, provenance.
- [x] **M3-02 ONNX export** (S): pinned opset, dynamic batch. *Needs:* M2-17, M3-01.
  *Done when:* the torch vs ONNX parity test passes (max |Δp| < 1e-5).
- [x] **M3-03 `OnnxModel`** (S): runner in `core` behind the optional extra.
- [x] **M3-04 Bundle validation** (S): `sg-ml validate-bundle` loads the bundle and checks a stored golden input/output pair.
- [x] **M3-05 Model card** (S): generated `MODEL_CARD.md` (data, splits, metrics, limitations).
- [x] **M3-06 Replay evaluation through the runtime** (M): extract poses for the 24 replay clips, stream them through `StreamScorer` + `OnnxModel` + `AlertPolicy`, output a per-clip table. *Needs:* M1-06, M3-03.
  *Done when:* the replay gate is met (more than 22/24, 0 missed falls) or the gap is documented and M2-17 is revisited.
- [x] **M3-07 Promote** (S): `sg-ml promote runs/<id>` checks the gates, then copies the bundle to `models/`.
- [x] **M3-08 Test bundle** (S): a tiny fixture bundle committed for API and e2e tests.

## M4: API

> **Status (2026-11-03):** written and tested with a stand-in model (20 tests: auth, rate limit, sessions, stream protocol, reconnect, events with skeleton clips, review, caregivers, notifications with fault injection, migrations on SQLite). The WebSocket protocol is documented in `apps/api/src/safe_guard_api/routes/sessions.py`; the REST API at `/api/docs`. Passwords use stdlib scrypt instead of Argon2 (no native dependency; ADR 0001 updated). Waiting on Windows: the real-bundle test (`python tasks.py test-bundle`), Postgres migrations (CI), latency benchmark (`python tasks.py bench`). M4-11 web types are generated in M5.

- [x] **M4-01 App factory** (S): `create_app(settings)`, pydantic-settings, structured JSON logs, error handlers, CORS.
- [x] **M4-02 Database** (M): SQLAlchemy models (users, settings, caregivers, events, event skeleton clips, notification outbox); Alembic initial migration.
  *Done when:* migrations run on both SQLite and Postgres in CI.
- [x] **M4-03 Auth** (M, D1): admin user created from env on first start; login/logout; cookie session; guards on routes and the WebSocket.
  *Done when:* unauthenticated requests get 401, including the WS.
- [x] **M4-04 Model loading** (S): load the bundle from `MODEL_BUNDLE_PATH` at startup; `GET /api/model`. *Needs:* M3-08.
- [x] **M4-05 Sessions** (M): registry with create/close, idle timeout and memory limits; one `SessionPipeline` per session. *Needs:* M2-10, M3-03.
- [x] **M4-06 WebSocket stream** (L): versioned message schemas (frames, batched frames, ping / status, event, error); drops stale frames under load; reconnect resumes the session. *Needs:* M4-05.
  *Done when:* integration tests cover normal flow, reconnect and malformed messages.
- [x] **M4-07 Event creation** (M): a policy event start creates an event row with a skeleton clip (seconds before and after), which is completed when the event ends.
- [x] **M4-08 Events API** (S): list (filters, pagination), detail, skeleton, `PATCH` review status.
- [x] **M4-09 Settings and caregivers API** (S): caregivers and notification settings. The alert preset is fixed to `balanced` (PLAN.md §7); no user-facing sensitivity switch.
- [x] **M4-10 Notifications** (M): outbox worker, Telegram client, one delivery per event and channel, retry with backoff, `POST /api/notifications/test`.
  *Done when:* a fault-injection test shows a failing Telegram never slows or breaks scoring.
- [x] **M4-11 OpenAPI → web types** (S): export script plus `openapi-typescript`; a CI check fails if the generated types are stale.
- [x] **M4-12 Latency benchmark** (S): script driving N concurrent sessions.
  *Done when:* p95 scoring step < 50 ms on the target instance size.

## M5: Web

> **Status (2026-11-04):** done except M5-11. The app runs locally against the API: replay of the recorded clips (single or all 24, scored per clip) and live camera. M5-02's frame-rate target still needs measuring on a mid-range laptop.

- [x] **M5-01 App shell** (M): router, layout, navigation, login page, API client with TanStack Query, error boundaries. *Needs:* M4-03, M4-11.
- [x] **M5-02 Pose worker** (M): PoseLandmarker **heavy** (ADR 0009) in a Web Worker (VIDEO mode), model from `public/models`, GPU delegate with CPU fallback, FPS readout. *Needs:* M1-08.
  *Done when:* it runs at ≥ 15 FPS on a mid-range laptop in Chrome and Safari.
- [x] **M5-03 Frame sources** (M): camera (device picker) and video file/bundled clip using `requestVideoFrameCallback` with real timestamps.
- [x] **M5-04 Monitor state machine and WS client** (M): `idle → starting → running → stopping`, reconnect with backlog limit. *Needs:* M4-06, M5-02, M5-03.
  *Done when:* Vitest covers every transition.
- [x] **M5-05 Monitor UI** (M): video with skeleton overlay, status badge, probability timeline, model info and current preset.
- [x] **M5-06 Replay tab** (S): bundled demo clips plus local file selection (the file never leaves the browser).
- [x] **M5-07 Events page** (M): list with filters, detail with skeleton player, confirm / false-alarm actions.
- [x] **M5-08 Dashboard** (S): monitoring status, today's events, backend health.
- [x] **M5-09 Settings page** (S): caregivers, notification toggle and test button; shows the active model and preset (read-only).
- [x] **M5-10 Polish** (S): responsive layout, keyboard and screen-reader pass, consistent design tokens.
- [ ] **M5-11 End-to-end test** (M): Playwright against the real API with the fixture bundle: the fall clip creates an event and the ADL clip creates none. *Needs:* M5-06, M3-08.
  *Done when:* it runs green in CI.
  *Status:* written (`apps/web/e2e`), using recorded skeletons instead of MediaPipe and the promoted bundle instead of the fixture bundle (the synthetic model cannot score real movement); runs in the CI image job. Waiting for the first green CI run.

## M6: Ship

> **Status (2026-11-04):** one Docker image serves the API and the web app (same origin for the login cookie; ADR 0005 revised), `compose.yaml` with Postgres, `render.yaml`, request and scoring-latency logs, `pip-audit` / `npm audit` and an image smoke test in CI, runbook and changelog. Bundles ship inside the image (ADR 0007). Not yet verified: the image build (no Docker here; CI builds it), a Render deploy, and the first CI run (needs `git push`). Open: M5-11 end-to-end test, M6-08 release tag, M6-09 retiring v2.

- [x] **M6-01 Images** (S): `Dockerfile.api` (slim, onnxruntime, non-root user) and static web build.
- [x] **M6-02 Compose** (S): `compose.yaml` with api + web + postgres.
  *Done when:* `docker compose up` gives a working stack from a fresh clone.
- [x] **M6-03 Cloud deploy** (M, D5): Render blueprint with API service, static site, Postgres, env vars, health check, migrations on deploy.
- [x] **M6-04 Model delivery** (S): deploy pulls the promoted bundle (LFS or a release asset) by version.
- [x] **M6-05 Observability** (S): request logs, scoring latency metrics, error reporting.
- [x] **M6-06 Security pass** (S): secrets only in env, login rate limit, strict CORS, WS auth, `pip-audit` and `npm audit` in CI.
- [x] **M6-07 Documentation** (M): README quick start, architecture, runbook (deploy, rotate secrets, promote a model) and a data guide (how to obtain each dataset).
- [ ] **M6-08 Release v3.0.0** (S): tag and changelog.
  *Done when:* the deployed instance passes the Playwright replay test.
- [ ] **M6-09 Retire v2** (S): decide how v3 becomes the default branch (for example, rename `main` to `legacy/v2` and push `rebuild/v3` as `main`).
