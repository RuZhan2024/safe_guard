# 0009. Pose model: MediaPipe Pose Landmarker heavy at confidence 0.5

- Status: Accepted
- Date: 2026-11-03

## Context
With `pose_landmarker_full` at the default confidence thresholds (0.5), pose QA found that people lying on the floor are often missed, especially in CAUCAFall's overhead, wide-angle view: on the 16 worst fall clips only 40% of descent frames and 17% of on-the-floor frames had a pose on the person.

`sg-ml compare-poses` re-extracted those 16 clips plus 4 well-detected controls with five settings. Detections were checked against the datasets' per-frame person boxes: a pose whose hip centre falls outside the (15%-enlarged) box counts as a ghost.

| Setting | Descent: on person / ghost | Floor: on person / ghost | Controls: ghost | ms/frame (1 CPU core) |
|---|---|---|---|---|
| full, 0.50 | 40% / 0% | 17% / 0% | 0% | 16 |
| full, 0.30 | 52% / 7% | 33% / 6% | 0% | 16 |
| full, 0.15 | 57% / 29% | 57% / 34% | 28–32% | 15 |
| heavy, 0.50 | 65% / 0% | 52% / 0% | 0% | 37 |
| heavy, 0.30 | 77% / 9% | 77% / 6% | 0% | 39 |

Low thresholds raise apparent coverage mostly by fitting skeletons to furniture (visible in spot checks: poses on the desk and monitor while the person lies on the floor).

## Decision
Use `pose_landmarker_heavy` (v1) with all thresholds at 0.5, in training and in the browser.

- A missing pose is visible to the model (the `valid` feature), a ghost pose is not, so a ghost is worse than a gap. heavy 0.5 is the only setting that improves coverage substantially with no ghosts.
- `sg-ml pose-qa` now reports the on-person and ghost rates against the annotated boxes for every clip, so a later change can be checked the same way.

## Consequences
- Re-extract all poses with the heavy model (about 2.3x slower offline).
- **Browser speed must be verified in M5-02** (target ≥ 15 FPS on a mid-range laptop with the GPU delegate). If heavy is too slow in the browser, revisit with `full` and accept lower coverage, rather than lowering thresholds.
- heavy 0.30 remains the next option if more coverage is needed; it would need a ghost filter first.
