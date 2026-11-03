# 0007. Large files: Git LFS for model bundles and replay clips

- Status: Proposed
- Date: 2026-11-03

## Context
Promoted models (`models/`) and the 24 replay test clips (about 110 MB in total) must be versioned with the code, but should not bloat the git history.

## Decision
- Track `models/**/*.onnx` and `tests/assets/replay/**` with Git LFS (see `.gitattributes`).
- Raw datasets, extracted poses and training runs are never committed (`data/`, `runs/` are git-ignored).

## Consequences
- Contributors need Git LFS installed (included with Git for Windows).
- GitHub LFS storage and bandwidth quotas apply; if they become a problem, bundles can move to release assets.
