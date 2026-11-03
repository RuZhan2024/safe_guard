# 0008. Windowing: 2.0 s windows at 25 Hz with a 0.25 s stride

- Status: Proposed
- Date: 2026-11-03

## Context
Pose streams arrive at variable frame rates (browser cameras typically 15–30 FPS; datasets 15–30 FPS). A fall's rapid descent lasts roughly 0.5–1.5 s.

## Decision
- Resample every pose stream to a fixed 25 Hz using real timestamps.
- Window length 2.0 s (50 frames), scored every 0.25 s in the product.
- These are starting values; M2-17 sweeps window length and the chosen values are written into the model bundle, which is the only place the runtime reads them from.

## Consequences
- Training and serving share the same resampling code, so frame-rate differences cannot cause train/serve skew.
