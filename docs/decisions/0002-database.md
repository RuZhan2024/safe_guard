# 0002. Database: SQLAlchemy with SQLite locally and Postgres in the cloud

- Status: Proposed
- Date: 2026-11-03

## Context
v2 maintained hand-written SQL for both MySQL and SQLite, a separate SQLite file for notifications, and an in-memory fallback, which meant three persistence paths.

## Decision
- SQLAlchemy 2 ORM with Alembic migrations; a single `SG_DATABASE_URL`.
- SQLite for local development and tests; Postgres for the cloud deployment.
- All tables (events, settings, caregivers, notification outbox) in the one database.
- No in-memory fallback: tests use a temporary SQLite file.

## Consequences
- One code path; schema changes are versioned migrations.
- CI runs the migrations against both SQLite and Postgres.

## Alternatives considered
- SQLite everywhere: simplest, but needs a persistent disk in the cloud and handles concurrent writers poorly.
- MySQL: no advantage over Postgres here.
