# Model card: test-fixture dev

Fall detection from body pose. The browser runs MediaPipe Pose Landmarker on the camera
image; only the skeleton reaches the server, which scores 2-second windows of movement
with a small temporal convolutional network and raises an alert through a fixed policy.

## Intended use

- Indoor monitoring of one person by a single fixed camera, as an aid to a caregiver.
- Not a medical device. Falls can be missed; it does not replace other safety measures.

## Inputs

- Pose model: `pose_landmarker_heavy` v1 (sha256 `64437af838a65d18…`). Poses from any other model are out of scope.
- Windows of 2 s resampled to 25 Hz, one every 0.25 s; 13 joints; 68 features per frame (positions, velocities, visibility, torso angle, valid flag).
- Windows with under 50% valid pose frames are not scored.

## Alert policy (default preset)

`balanced`: EMA alpha 1, enter 0.5, exit 0.4, 1 of 1, cooldown 30 s, confirmation 1.5 s (dropped if the person walks out of the picture first). Fitted on validation data only. Temperature 0.050.

## Training data

- train: synthetic 12 clips (4 falls)
- validation: synthetic 3 clips (1 falls)

## Results

Default preset, 95% Wilson intervals in brackets. *Training run*: the pipeline's own
evaluation. *Runtime*: the same clips streamed frame by frame through this bundle
(ONNX), exactly as the product scores them.

| Set | Falls caught (run) | Falls caught (runtime) | ADL clips with alert (runtime) | Clips correct (runtime) | Window AP | Median delay (s) |
| --- | --- | --- | --- | --- | --- | --- |
| synthetic test | 1/1 | 1/1 [0.21-1.00] | 0/2 | 3/3 [0.44-1.00] | 0.903 | 2.08 |

## Acceptance gates (PLAN.md §8)

- FAIL: CAUCAFall test: event recall >= 0.95 (set not evaluated)
- FAIL: Replay: >= 23/24 clips correct with 0 missed falls (set not evaluated)

## Limitations

- **Camera viewpoint.** Training data comes from wall- or corner-mounted cameras. From a
  steep overhead camera, falls away from the camera look unlike the training falls and
  can be missed (docs/data-notes.md finding 8).
- **Little everyday-activity footage.** Each test split holds only minutes of ADL video,
  so false-alert rates per hour are rough.
- **One training seed.** Differences of a few points between models are within noise.
- **Pose detection.** MediaPipe often loses people lying on the floor; the policy does
  not cancel an alert when that happens, but a fall that is never seen is not detected.
- **Delay.** The 1.5 s confirmation adds to the alert delay by design.

## Provenance

- Run `20261103-231225-smoke` (experiment `smoke`), git `9a87159-dirty`, data index `f267bb1be9d112d6`, torch `2.15.0+cpu`.
- Bundle created 2026-11-03T23:12:28+00:00; ONNX opset 18; model sha256 `532f14e503386258…`.
