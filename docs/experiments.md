# Experiments

Training runs for M2 and the model chosen for the product. Every run folder
(`runs/<timestamp>-<name>/`) holds its config, git revision, data fingerprint, metrics,
alert presets, per-alert diagnostics and saved scores; this page summarises them.

## Protocol

- **Training and model choice use the public datasets only** (CAUCAFall, LE2i): models,
  features and alert settings are chosen on their validation splits.
- **The 24 own recordings measure generalisation** to a new camera and room. They are never
  used for training, for choosing between models, or for setting thresholds.
- Honest caveat: the replay clips have been *inspected* to understand errors (findings 7-8
  in data-notes.md), and two design ideas came from that inspection: the 1.5 s confirmation
  and testing body-centred features (v2's design). Both were then judged on validation
  data, but the replay score is no longer a fully untouched estimate. A small new set of
  recordings that nobody looks at before the final run would restore one.

## Product model

**Since 2026-11-04: the seed ensemble `mixed_tcn_ens`, bundle `safe-guard-3.0.0-rc.2`**
(run `runs/20261104-124520-mixed_tcn_ens`); see "Seed ensemble" below. The single model
that was locked first is kept here for reference.

## First locked model (2026-11-03, rc.1)

**`mixed_tcn`, run `runs/20261103-222528-mixed_tcn`** (git `71d7ef7`, index
`1819db80b4b2b1db`, poses `pose_landmarker_heavy-v1-64437af8`, torch 2.15.0+cpu, seed 42).

- TCN, 104,577 parameters, trained on CAUCAFall + LE2i train splits, best epoch 20.
- FeatureSpec v2 defaults: 25 Hz, 2.0 s windows every 0.25 s, 13 joints, windows with
  under 50% valid pose frames are not scored.
- Temperature 1.77 (validation ECE 0.056 → 0.063).
- Product alert preset `balanced`, fitted on validation: EMA α 0.3, enter 0.65, exit 0.55,
  1 of 1, cooldown 30 s, **confirmation 1.5 s** (the alert is dropped if the person walks
  out of the picture first; data-notes.md finding 8).

### Results (balanced preset)

95% Wilson intervals in brackets.

| Set | Falls caught | ADL clips with a false alert | Clips correct | Window AP | Median delay |
| --- | --- | --- | --- | --- | --- |
| Validation (CAUCAFall + LE2i) | 29/29 [0.88–1.00] | 1/17 | 45/46 | 0.943 | 2.35 s |
| CAUCAFall test | 10/10 [0.72–1.00] | 1/10 | 19/20 | 0.965 | 2.28 s |
| LE2i test | 15/19 [0.57–0.91] | 0/7 | 22/26 | 0.904 | 2.42 s |
| Replay (own camera, per clip) | 8/12 [0.39–0.86] | 1/12 | **19/24** [0.60–0.91] | – | – |

### Against the acceptance gates (PLAN.md §8)

- CAUCAFall test recall ≥ 0.95: **met** (10/10).
- Replay ≥ 23/24 with 0 missed falls, policy fitted on validation only: **not met**
  (19/24, 4 missed falls, 1 false alert). The policy and the confirmation rule were not
  tuned on replay.

Replay errors:

- Missed falls: `corridor_back_1`, `corridor_front_1`, `corridor_side_1`,
  `kitchen_front_1`. All are falls away from the steep overhead camera shortly after
  walking in. From that viewpoint a fall moves the body up the image, while both training
  datasets show falls as the hips dropping down the image (data-notes.md finding 8). This
  is a gap in the training data; the planned fix is training footage from the target
  camera, keeping these 24 clips as the test set.
- False alert: `kitchen_lie_1` at 38.0 s, close to the end of the clip.

### In the product (browser, 2026-11-04)

All 24 replay clips run through the web app ("Run all 24 clips"): MediaPipe Pose Landmarker
heavy in the browser (GPU, Web Worker, 15 frames/s = every frame of the 15 fps clips, about
35 ms per frame), streamed to the local API with this bundle.

- **18/24 correct** [0.55-0.88]: falls 7/12, ADL clips with an alert 1/12.
- 22 of 24 clip decisions match the offline runtime evaluation. The two differences:
  `kitchen_back_1` (fall) was missed in the browser but caught offline, and the false alert
  moved from `kitchen_lie_1` (offline) to `corridor_squat_2` (browser). Both are borderline
  clips; the browser's pose estimates (WebAssembly/GPU) differ slightly from the Python
  extraction used for training.
- Scoring latency (`python -m safe_guard_api.bench`, 8 sessions, 2-CPU container): median
  1.4 ms, p95 2.2 ms per scoring step (target < 50 ms).

## Why this run

Model selection follows PLAN.md stage 5 (validation only). The product has to work on
cameras unlike either dataset, so the candidates are the models trained *and validated* on
both datasets; the single-dataset models are validated on one camera family and cannot be
compared with them on equal terms.

| Candidate | Validation AP | Validation falls | Validation ADL clips with alert |
| --- | --- | --- | --- |
| `mixed_tcn` | 0.943 | 29/29 | 1/17 |
| `mixed_tcn_inframe` (adds the in-frame check) | 0.957 | 29/29 | 1/17 |

The event results on validation are identical, and the AP difference comes from a single
seed. The tie goes to the simpler pipeline (default features, no extra gate). Replay also
ranks `mixed_tcn` higher (19/24 against 15/24). Replay was not used for the choice, but the
tie-break and the replay ranking point the same way, so this choice is not fully
independent of replay.

## Seed ensemble, 2026-11-04 (adopted)

`mixed_tcn_ens` (`sg-ml ensemble`, `python tasks.py ensemble`) averages the logits of the
three `mixed_tcn` seeds (s42, s43, s44) and is exported as one ONNX graph. Rule set before
the run: adopt it if its validation results are at least the single-seed mean
(AP 0.960, 45.3 clips correct).

| Model | Val AP | Val clips correct | Val ADL clips with alert | CAUCAFall test | LE2i test falls | Replay (information) |
| --- | --- | --- | --- | --- | --- | --- |
| `mixed_tcn` seeds (mean) | 0.960 ± 0.016 | 45.3 / 46 | 0.7 / 17 | 10 / 10 | 15.3 / 19 | 17.0 ± 2.0 / 24 |
| `mixed_tcn_ens` (run `20261104-124520`) | **0.971** | **46 / 46** | 0 / 17 | 10 / 10, 1 false alert | 16 / 19 | 18 / 24 |

Decision: **adopted**; it meets the rule and removes the luck of picking one seed. Balanced
preset fitted on validation: EMA α 0.3, enter 0.55, exit 0.45, 1 of 1, confirmation 1.5 s.
Replay (not used for the decision): falls 8/12, false alerts on `kitchen_lie_1` and
`kitchen_lie_2`.

In the product (browser, 2026-11-04, "Run all 24 clips", GPU worker at 15 frames/s):
**16/24** [0.47-0.82], falls 7/12, ADL clips with an alert 3/12. 20 of 24 clip decisions
match the offline runtime evaluation; the four that differ are borderline clips where the
browser's poses differ slightly from the Python extraction: `corridor_back_1` (fall) missed
in the browser; `kitchen_lie_1` no longer a false alert, `corridor_squat_2` and
`kitchen_sit_2` new false alerts. rc.1 scored 18/24 in the same test. With one browser run
per model and a seed spread of 15-19 offline, this difference is within noise; it does not
change the validation-based choice.

**Members' disagreement.** The exported graph has a second output, the three members'
logits. Their spread (standard deviation of the calibrated probabilities) is sent with every
status message and shown on the Monitor page as "model agreement", replacing v2's
MC-dropout uncertainty. The alert policy can also require agreement before an alert starts
(`max_spread`); the ensemble's policy search tries no gate and gates of 0.05, 0.1 and 0.2,
and the gate is used only if it wins on validation. Result: it does not. With the chosen
settings every gate gives the same 46/46 (gate 0.05 only delays alerts, median 2.20 s
against 2.17 s), so the tie goes to no gate. The disagreement is still shown in the product.
Rerunning the ensemble with the gate search reproduced the first ensemble run's results
exactly.

## Slow pose estimation (frame-rate check), 2026-11-04

On a slow computer the browser's pose engine skips frames. `python tasks.py fps`
(`sg-ml fps-check`) streams the public validation and test clips through rc.2's runtime path
after dropping frames to 15, 10, 7.5 and 5 frames/s (one frame kept per time slot). The
replay clips are not used.

| Frames/s | Val clips correct (CAUCAFall + LE2i) | Val falls | CAUCAFall test | LE2i test |
| --- | --- | --- | --- | --- |
| every frame | 46/46 | 29/29 | 19/20 | 23/26 |
| 15 | 45/46 | 29/29 | 19/20 | 23/26 |
| 10 | 45/46 | 29/29 | 19/20 | 23/26 |
| 7.5 | 44/46 | 29/29 | 19/20 | 24/26 |
| 5 | 46/46 | 29/29 | 19/20 | 23/26 |

Every validation fall is caught at every rate; the differences are one or two ADL clips
going either way, and the median delay stays at about 2 s. The runtime resamples each window
to 25 Hz, so fewer frames only coarsen the movement. Decision: **no low-frame-rate handling
is needed**. The Monitor page now warns only below
5 frames/s, the lowest rate tested.

## Person-box crop view and three seeds, 2026-11-04

`mixed_tcn_crop` adds a second training view of every training clip: poses extracted from
the datasets' person-box crops (v2's c2_bbox, `sg-ml extract-poses --crop`). Validation and
test use full-frame poses. Crop extraction recovers most lost poses: mean detection 90% ->
98% on the first 51 clips, e.g. CAUCAFall s06 fall_left 18% -> 100%. Both experiments were
trained with seeds 42, 43 and 44 (`python tasks.py compare`).

| Experiment | Val AP | Val clips correct | Val ADL clips with alert | CAUCAFall test falls | LE2i test falls | Replay (information) |
| --- | --- | --- | --- | --- | --- | --- |
| `mixed_tcn` (s42, s43, s44) | 0.960 ± 0.016 | 45.3 ± 0.6 / 46 | 0.7 / 17 | 10 / 10 | 15.3 / 19 | 17.0 ± 2.0 / 24 (19, 17, 15) |
| `mixed_tcn_crop` | 0.967 ± 0.006 | 46.0 ± 0.0 / 46 | 0.0 / 17 | 10 / 10 | 15.0 / 19 | 14.7 ± 1.5 / 24 (13, 16, 15) |

Decision: **crop view not adopted.** On validation it is slightly better and steadier
(every seed 46/46), but the gain is within the baseline's seed spread, which was the
condition set beforehand for switching. For information only, the replay clips point the
other way (14.7 vs 17.0): training on cleaner poses does not carry over to a new camera.

Other findings:

- Training is reproducible: the seed-42 rerun matches the locked run exactly (val AP 0.943,
  replay 19/24).
- Seed alone moves replay between 15 and 19 of 24. The locked model's 19/24 is the best of
  the three seeds; about 17 ± 2 is the fairer expectation for this recipe.
- Validation does not predict replay: the best validation seed (s43, AP 0.975, 46/46) scores
  17/24, the weakest (s42, 0.943) 19/24.

## Body-centred features (v2's design), 2026-11-04

Positions and velocities relative to each frame's own hip centre (`center: frame`), with and
without the hip centre's own velocity as extra channels. Same data, model and seed as
`mixed_tcn`; chosen or rejected on validation only.

| Experiment | Val AP | Val falls | Val ADL clips with alert | CAUCAFall test falls | LE2i test falls | Replay (for information) |
| --- | --- | --- | --- | --- | --- | --- |
| `mixed_tcn` (locked) | 0.943 | 29/29 | 1/17 | 10/10 | 15/19 | 19/24 |
| `mixed_tcn_inframe` | 0.957 | 29/29 | 1/17 | 10/10 | 15/19 | 15/24 |
| `mixed_tcn_body` | 0.956 | 29/29 | 1/17 | 8/10 | 15/19 | 18/24 |
| `mixed_tcn_body_root` | 0.954 | 29/29 | 0/17 | 9/10 | 16/19 | 16/24 |

Decision: **not adopted.** On validation all four are within one clip and 0.015 AP of each
other, which is inside single-seed noise, so there is no evidence that body-centred features
are better; the locked model stays. They also did not change the replay picture: the
body-centred model caught one more fall away from the camera (`corridor_side_1`) but missed
another (`kitchen_back_1`) and raised two false alerts. Telling these variants apart would
need several seeds per variant.

## All runs of 2026-11-03 (balanced preset)

Replay is "clips correct / 24". Rounds after the first baselines (runs `20261103-2131*`):
1. strict in-frame gate, later rejected (`20261103-214*`);
2. gate off (`20261103-215*`);
3. 1.5 s confirmation (`20261103-222*`).

| Experiment | Train | R1 replay | R2 replay | R3 replay | R3 CAUCAFall test falls | R3 val AP |
| --- | --- | --- | --- | --- | --- | --- |
| `caucafall_tcn` | CAUCAFall | 9 | 13 | 19 | 9/10 | 0.837 |
| `mix25_tcn` | CAUCAFall + 25% LE2i | 15 | 13 | 14 | 9/10 | 0.874 |
| `le2i_tcn` | LE2i | 12 | 13 | 16 | 10/10 | 0.997 |
| `mixed_tcn` | CAUCAFall + LE2i | 14 | 13 | **19** | 10/10 | 0.943 |
| `mixed_tcn_inframe` | CAUCAFall + LE2i | – | 10 | 15 | 10/10 | 0.957 |

What each round taught us is recorded in data-notes.md findings 7–8.

## Retraining with new footage

When target-camera clips are added (as a new dataset with its own train/val split), rerun
`python tasks.py train`. Re-lock by the same rule and update this page. Replay stays a test
set throughout.
