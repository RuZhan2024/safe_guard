# Model card: safe-guard 3.0.0-rc.1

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

`balanced`: EMA alpha 0.3, enter 0.65, exit 0.55, 1 of 1, cooldown 30 s, confirmation 1.5 s (dropped if the person walks out of the picture first). Fitted on validation data only. Temperature 1.770.

## Training data

- train: caucafall 60 clips (30 falls), le2i 78 clips (58 falls)
- validation: caucafall 20 clips (10 falls), le2i 26 clips (19 falls)

## Results

Default preset, 95% Wilson intervals in brackets. *Training run*: the pipeline's own
evaluation. *Runtime*: the same clips streamed frame by frame through this bundle
(ONNX), exactly as the product scores them.

| Set | Falls caught (run) | Falls caught (runtime) | ADL clips with alert (runtime) | Clips correct (runtime) | Window AP | Median delay (s) |
| --- | --- | --- | --- | --- | --- | --- |
| caucafall test | 10/10 | 10/10 [0.72-1.00] | 1/10 | 19/20 [0.76-0.99] | 0.965 | 2.28 |
| le2i test | 15/19 | 15/19 [0.57-0.91] | 0/7 | 22/26 [0.66-0.94] | 0.904 | 2.42 |
| replay test | 8/12 | 8/12 [0.39-0.86] | 1/12 | 19/24 [0.60-0.91] | - | - |

## Acceptance gates (PLAN.md §8)

- PASS: CAUCAFall test: event recall >= 0.95 (falls 10/10, ADL clips with an alert 1/10, clips correct 19/20)
- FAIL: Replay: >= 23/24 clips correct with 0 missed falls (falls 8/12, ADL clips with an alert 1/12, clips correct 19/24)

Promoted with failed gates. Reason: Replay gate not met (19/24; 4 falls away from the overhead camera missed). Accepted to build the product; to be retrained with target-camera footage. See docs/experiments.md.

### Replay clips handled wrongly (runtime)

- `replay/corridor_back_1`: missed fall
- `replay/corridor_front_1`: missed fall
- `replay/corridor_side_1`: missed fall
- `replay/kitchen_front_1`: missed fall
- `replay/kitchen_lie_1`: false alert at [38.0] s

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

- Run `20261103-222528-mixed_tcn` (experiment `mixed_tcn`), git `71d7ef7`, data index `1819db80b4b2b1db`, torch `2.15.0+cpu`.
- Bundle created 2026-11-03T22:51:45+00:00; ONNX opset 18; model sha256 `075edf6ebcad5cfb…`.
