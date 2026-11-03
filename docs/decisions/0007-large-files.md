# 0007. Large files: model bundles in plain git; replay clips decided with the e2e test

- Status: Accepted (revised 2026-11-03)
- Date: 2026-11-03

## Context
Promoted models (`models/`) must be versioned with the code. The first plan was Git LFS for
`models/**/*.onnx` and the 24 replay clips (about 110 MB). In practice:

- a promoted bundle is under 1 MB (ONNX model about 460 KB, golden inputs about 190 KB);
- Git LFS is not installed on the development machine, and every clone, CI run and deploy
  would need it, plus GitHub LFS storage and bandwidth quotas.

## Decision
- Commit model bundles as normal files. `sg-ml promote` refuses a bundle over 20 MB, so a
  large file cannot slip in unnoticed.
- Raw datasets, extracted poses and training runs are never committed (`data/`, `runs/`
  are git-ignored).
- How the replay clips reach the end-to-end test is decided with that test (M5-11): a few
  short clips in git, or a download step.

## Consequences
- No extra tooling for contributors, CI or deployment.
- Each promoted version adds under 1 MB to the history; old versions can be removed from
  `models/` (they stay in history).

## Alternatives considered
- Git LFS: needs installing everywhere and has quotas; not worth it for sub-megabyte files.
- Release assets: an extra download step for every run of the API.
