# 0003. Datasets in scope

- Status: Proposed
- Date: 2026-11-03

## Context
Raw datasets available locally: CAUCAFall, LE2i and MUVIM. MUVIM is distributed under a restricted licence. URFD is not on disk.
We also have 24 self-recorded replay clips (corridor and kitchen; 12 falls, 12 ADL).

## Decision
- Training and validation: CAUCAFall and LE2i, with splits grouped by subject (CAUCAFall) and by scene (LE2i).
- Cross-dataset evaluation in both directions (CAUCAFall → LE2i, LE2i → CAUCAFall).
- The 24 self-recorded clips are an **external test set only**, never used for training, tuning or threshold fitting.
- MUVIM: optional, added only if the licence allows its use for this project.
- URFD: only if downloaded later.

## Consequences
- Results on the replay clips are an honest estimate of real-world behaviour in our own environment.
- Dataset paths are configured in `configs/datasets/*.yaml`; raw data is never committed.
