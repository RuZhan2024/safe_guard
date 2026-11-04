# Model card: safe-guard 3.0.0-rc.2

Fall detection from body pose. The browser runs MediaPipe Pose Landmarker on the camera
image; only the skeleton reaches the server, which scores 2-second windows of movement
with an ensemble of small temporal convolutional networks (trained with different seeds; their logits are averaged) and raises an alert through a fixed policy.

## Intended use

- Indoor monitoring of one person by a single fixed camera, as an aid to a caregiver.
- Not a medical device. Falls can be missed; it does not replace other safety measures.

## Inputs

- Pose model: `pose_landmarker_heavy` v1 (sha256 `64437af838a65d18…`). Poses from any other model are out of scope.
- Windows of 2 s resampled to 25 Hz, one every 0.25 s; 13 joints; 68 features per frame (positions, velocities, visibility, torso angle, valid flag).
- Windows with under 50% valid pose frames are not scored.

## Alert policy (default preset)

`balanced`: EMA alpha 0.3, enter 0.55, exit 0.45, 1 of 1, cooldown 30 s, confirmation 1.5 s (dropped if the person walks out of the picture first). Fitted on validation data only. Temperature 1.247.

## Training data

- train: caucafall 60 clips (30 falls), le2i 78 clips (58 falls)
- validation: caucafall 20 clips (10 falls), le2i 26 clips (19 falls)

## Results

Default preset, 95% Wilson intervals in brackets. *Training run*: the pipeline's own
evaluation. *Runtime*: the same clips streamed frame by frame through this bundle
(ONNX), exactly as the product scores them.

| Set | Falls caught (run) | Falls caught (runtime) | ADL clips with alert (runtime) | Clips correct (runtime) | Window AP | Median delay (s) |
| --- | --- | --- | --- | --- | --- | --- |
| caucafall test | 10/10 | 10/10 [0.72-1.00] | 1/10 | 19/20 [0.76-0.99] | 0.971 | 1.93 |
| le2i test | 16/19 | 16/19 [0.62-0.94] | 0/7 | 23/26 [0.71-0.96] | 0.939 | 2.21 |
| replay test | 8/12 | 8/12 [0.39-0.86] | 2/12 | 18/24 [0.55-0.88] | - | - |

## Acceptance gates (PLAN.md §8)

- PASS: CAUCAFall test: event recall >= 0.95 (falls 10/10, ADL clips with an alert 1/10, clips correct 19/20)
- FAIL: Replay: >= 23/24 clips correct with 0 missed falls (falls 8/12, ADL clips with an alert 2/12, clips correct 18/24)

Promoted with failed gates. Reason: Replay gate not met (18/24; 4 falls away from the overhead camera missed, 2 false alerts on lying down). Seed ensemble chosen on validation only; to be retrained with target-camera footage. See docs/experiments.md.

### Replay clips handled wrongly (runtime)

- `replay/corridor_front_1`: missed fall
- `replay/corridor_side_1`: missed fall
- `replay/kitchen_back_1`: missed fall
- `replay/kitchen_front_1`: missed fall
- `replay/kitchen_lie_1`: false alert at [38.0] s
- `replay/kitchen_lie_2`: false alert at [10.75] s

## Limitations

- **Camera viewpoint.** Training data comes from wall- or corner-mounted cameras. From a
  steep overhead camera, falls away from the camera look unlike the training falls and
  can be missed (docs/data-notes.md finding 8).
- **Little everyday-activity footage.** Each test split holds only minutes of ADL video,
  so false-alert rates per hour are rough.
- **Seed noise.** Single models trained with different seeds differ by a few points; the ensemble averages that out but does not remove it. The members' spread (output `member_logits`) is reported as uncertainty.
- **Pose detection.** MediaPipe often loses people lying on the floor; the policy does
  not cancel an alert when that happens, but a fall that is never seen is not detected.
- **Delay.** The 1.5 s confirmation adds to the alert delay by design.

## Provenance

- Run `20261104-124520-mixed_tcn_ens` (experiment `mixed_tcn_ens`), git `d23518f`, data index `1819db80b4b2b1db`, torch `2.15.0+cpu`.
- Bundle created 2026-11-04T12:48:24+00:00; ONNX opset 18; model sha256 `e8a8d210fd579880…`.
