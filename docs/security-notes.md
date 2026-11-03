# Security notes

Known dependency advisories that have been reviewed and accepted, with the reason. Reviewed again in task M6-06 and whenever `python tasks.py audit` reports something new.

| Advisory | Package (via) | Severity | Scope | Decision | Reviewed |
|---|---|---|---|---|---|
| [GHSA-g3hv-75wg-m249](https://github.com/advisories/GHSA-g3hv-75wg-m249) | `minimatch` < 11.0.1 (via `eslint`, `typescript-eslint`) | Moderate (denial of service on crafted glob patterns) | Dev-only: runs in the linter on our own source files, never in the shipped app | **Accepted.** Every current ESLint release depends on it; forcing a newer `minimatch` with an npm override is known to break ESLint on Windows. Re-check when ESLint or typescript-eslint updates. | 2026-11-03 |

Resolved:

| Advisory | Package | Fix | Date |
|---|---|---|---|
| [GHSA-5gmw-xhrv-c9v3](https://github.com/advisories/GHSA-5gmw-xhrv-c9v3), [GHSA-85c8-ppgw-ccpr](https://github.com/advisories/GHSA-85c8-ppgw-ccpr) (critical) | `tinypool` via `vitest` 3 | Upgraded to `vitest` 5 | 2026-11-03 |
| [GHSA-82fw-gwwq-j7x9](https://github.com/advisories/GHSA-82fw-gwwq-j7x9), [GHSA-qxg6-89mg-rqv8](https://github.com/advisories/GHSA-qxg6-89mg-rqv8) | `@vitest/mocker` via `vitest` 3 | Upgraded to `vitest` 5 | 2026-11-03 |
