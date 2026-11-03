# 0005. Deployment target: Render

- Status: Proposed
- Date: 2026-11-03

## Context
v2 was deployed on Render (backend web service with a persistent disk for SQLite, frontend static site).

## Decision
- Render blueprint (`deploy/render.yaml`) with: API web service (Docker), static site for the web app, managed Postgres.
- Migrations run on deploy; health check on `/api/health`.
- Secrets (`SG_SECRET_KEY`, admin password, Telegram token) are set as Render environment variables, never committed.

## Consequences
- No persistent disk needed for the API (state lives in Postgres).
- Docker images keep the deployment portable to another host if needed.
