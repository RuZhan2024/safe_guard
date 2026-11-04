# Runbook

How to run, deploy and maintain Safe Guard v3. Commands are run from the repository root.

## Run locally (development)

```
python tasks.py setup      # once: Python and web dependencies, then all checks
python tasks.py api        # terminal 1: API on http://127.0.0.1:8000 (keeps running)
python tasks.py dev        # terminal 2: web app on http://localhost:5173 (keeps running)
```

Log in as `admin@example.com` / `admin` (development defaults; set `SG_ADMIN_EMAIL` and
`SG_ADMIN_PASSWORD` in `.env` before the first start to choose others). The API serves the
newest bundle in `models/` and offers the clips in `data/replay_clips` on the Monitor page.

If VS Code types its venv activation command into a running terminal, Windows asks
"Terminate batch job (Y/N)?": answer `N`, or turn off `python.terminal.activateEnvironment`.

## Run the production image locally

```
docker compose up --build   # needs SG_SECRET_KEY and SG_ADMIN_PASSWORD in .env
```

Open http://localhost:8000. Postgres data is kept in the `pgdata` volume.

## End-to-end test

`apps/web/e2e/replay.e2e.ts` logs in, replays a recorded fall and a walking clip (their
skeletons, with blank videos; see `apps/web/e2e/fixtures/README.md`), checks that only the
fall raises an alert, then opens and reviews the event. It runs against any running stack:

```
# PowerShell; the dev server (python tasks.py api + python tasks.py dev) or the image
$env:SG_E2E_URL = "http://localhost:5173"   # vite listens on localhost (IPv6 on Windows)
$env:SG_E2E_PASSWORD = "<admin password>"
python tasks.py e2e
```

CI runs it against the Docker image (job "Docker image and end-to-end test"); after a
deploy, point `SG_E2E_URL` at the service to check it. The test raises one real event,
which then shows in the event list (reviewed as a confirmed fall).

## Deploy to Render

1. Push the repository to GitHub.
2. In Render: New → Blueprint → select the repository (`render.yaml`).
3. Enter `SG_ADMIN_EMAIL`, `SG_ADMIN_PASSWORD` and, for caregiver alerts,
   `SG_TELEGRAM_BOT_TOKEN`. `SG_SECRET_KEY` is generated.
4. After the deploy, open the service URL, log in, add caregivers in Settings and send a
   test message.

Keep the web service at one instance: monitoring sessions are held in memory.

## Promote a new model

```
python tasks.py train                                        # or one experiment: sg-ml train <config>
sg-ml export runs/<run>                                      # bundle + parity + runtime evaluation
sg-ml promote runs/<run>/bundle --version <x.y.z>            # refuses if a gate fails
git add models/safe-guard-<x.y.z> && git commit -m "Promote model <x.y.z>"
```

Choose the run on validation results only (docs/experiments.md). `--accept-failed-gates
"<reason>"` promotes despite a failed gate and records the reason in the bundle and model
card. The API serves the newest bundle in `models/` (by creation time); remove or move an
older folder to roll back, or set `SG_MODEL_BUNDLE_PATH` to a specific bundle.

## Rotate secrets

- `SG_SECRET_KEY`: change it and restart; every login cookie becomes invalid.
- Admin password: the account is created on the first start only. To change it later,
  log out everywhere and update the `password_hash` (scrypt, see
  `safe_guard_api.security.hash_password`), or start with a fresh database.
- Telegram token: replace `SG_TELEGRAM_BOT_TOKEN` and restart; check with the test button.

## Operations

- Health: `GET /api/health` (no login).
- Logs: one line per API request (method, path, status, ms) and, when a monitoring session
  closes, its number of scored windows and scoring latency (p50/p95). JSON in production.
- Latency check: `python tasks.py bench` (target p95 < 50 ms per scoring step).
- Notifications: failed deliveries are retried with backoff (up to 5 attempts) and never
  delay scoring; their state is in the `notifications` table.
