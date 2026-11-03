# 0001. Authentication: single admin login with a cookie session

- Status: Proposed
- Date: 2026-11-03

## Context
v2 had no authentication, so a public deployment exposed the event history, caregiver details and the monitor to anyone with the URL. v3 is a single-household product with one operator.

## Decision
- One admin account, created on first start from `SG_ADMIN_EMAIL` / `SG_ADMIN_PASSWORD`.
- Password hashed with scrypt from the Python standard library (memory-hard like Argon2, with no native dependency to install on Windows or in the container); login returns an HTTP-only, `SameSite=Lax`, `Secure` (in production) session cookie signed with `SG_SECRET_KEY`.
- All `/api/*` routes and the WebSocket require the session, except `/api/health` and `/api/auth/login`.
- Login is rate-limited.

## Consequences
- Simple to run and to test; no external identity provider.
- Multi-user roles (for example, several caregivers logging in) would need a new ADR.

## Alternatives considered
- No auth (as v2): rejected for any public deployment.
- OAuth / external provider: unnecessary for one operator, adds setup.
