# 0005. Deployment target: one Docker image on Render, with managed Postgres

- Status: Accepted (revised 2026-11-04)
- Date: 2026-11-03

## Context
v2 was deployed on Render as a backend web service with a persistent disk for SQLite and a
separate static site for the frontend. v3 logs in with an HTTP-only session cookie
(ADR 0001); a web app on another domain would need cross-site cookies (`SameSite=None`),
which browsers increasingly block.

## Decision
- **One image** (`Dockerfile`) builds the web app and serves it from the API process, so
  pages, REST calls and the WebSocket share one origin and the cookie just works.
- Render blueprint (`render.yaml`): that image as a Docker web service (one instance:
  monitoring sessions are held in memory) and a managed Postgres.
- Migrations run at startup; health check on `/api/health`.
- Secrets (`SG_SECRET_KEY`, admin password, Telegram token) are Render environment
  variables, never committed; the API refuses to start in production without them.
- `compose.yaml` runs the same image with Postgres on any machine with Docker.

## Consequences
- No persistent disk needed (state lives in Postgres); no CORS configuration in production.
- Scaling past one instance would need shared session state (sticky sessions or moving the
  pipeline state out of process): a new ADR if it is ever needed.
- The image is portable to any container host.
