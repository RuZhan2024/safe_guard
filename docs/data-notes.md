# Data notes

Findings from building the clip index (M1), and what they mean for the next milestones. The numbers come from [data-report.md](data-report.md) (index fingerprint `50bc20801a7329fb`, 2026-11-03).

## What we have

| Dataset | Clips | Falls | ADL clips | ADL time | Use |
|---|---|---|---|---|---|
| CAUCAFall | 100 | 50 | 50 | 8.4 min | Train / val / test, split by subject |
| LE2i (4 annotated scenes) | 130 | 96 | 34 | 10.2 min | Train / val / test, split by clip |
| Replay (own recordings) | 24 | 12 | 12 | 5.4 min | External test only |

MUVIM (297 fall and 99 non-fall recordings) is on disk but not ingested; see ADR 0003.

## Findings

1. **The two datasets label falls differently.** CAUCAFall marks every frame from the fall onwards as "fall", including lying on the floor (median labelled span 6.9 s). LE2i marks only the descent (median 0.98 s). The index keeps both as recorded (`fall_label: onset_to_end` vs `descent`); M2-04 must turn them into one consistent window label. Proposed rule: use the fall **onset** from both datasets and label windows that contain the descent, taking the descent as `[onset, onset + 1.5 s]` for CAUCAFall.
2. **There is very little ADL footage.** Every test split holds only a few minutes of non-fall video (CAUCAFall test: about 2 minutes). A single false alert in 2 minutes reads as 30 false alerts per hour, so the gate "≤ 1 false alert per hour" in PLAN.md §8 cannot be measured reliably on this data. Options, to decide before M2-14:
   - report false alerts as a count over all ADL test clips combined, alongside the per-hour rate;
   - add more everyday-activity footage: record longer ADL sessions in the corridor and kitchen, and/or use MUVIM's non-fall recordings if its licence allows.
3. **LE2i is not uniform.** The README says 320×240 at 25 fps, but 60 clips are 24 fps and 25 of those are 320×180. Each clip's own frame rate is used, and resampling to a fixed rate (M2-02) removes the difference.
4. **LE2i has no subject ids** and only two distinct rooms, so its split is by clip and the same actors appear in train and test. LE2i test results will be optimistic; headline numbers come from CAUCAFall (subject-grouped) and the replay set.
5. **CAUCAFall quirks handled in the adapter:** two folders name their label files differently (`cfs1-00001.txt` rather than `cas100001.txt`); a few folders contain duplicate label files with a letter suffix (ignored); label files can outnumber video frames by one (fall end clamped to the video length).
6. **Replay clips are scored per clip**, as in the v2 report: a fall clip counts as detected if it raises any alert, an ADL clip as a false alarm if it raises one. So all 24 clips are in the index without fall times. Filling in `fall_start_s` / `fall_end_s` in `configs/datasets/replay.yaml` (optional) would add delay measurement.

7. **MediaPipe often loses people lying on the floor in CAUCAFall.** Pose extraction (MediaPipe Pose Landmarker full, 2026-11-03) detected a person in 87% of CAUCAFall frames, 89% of LE2i and 74% of replay frames. Around the fall onset (1 s before to 2 s after), 9 of 50 CAUCAFall falls and 7 of 96 LE2i falls have under 70% detection; `caucafall/s08/fall_forward` has none at all. Spot checks show a different cause per dataset:
   - CAUCAFall: the person is clearly visible lying on the floor, but the overhead, wide-angle camera view defeats the pose model. This hits exactly the moments that matter.
   - Replay corridor clips: the person is mostly far away or out of frame, which is harmless.

   Because the browser uses the same model, the product sees the same gaps. A comparison of pose settings, checked against the datasets' person boxes, showed that lowering thresholds mostly adds "ghost" skeletons fitted to furniture, while the `heavy` model at the default thresholds raises on-person coverage of the worst clips from 40% to 65% (descent) and 17% to 52% (floor) with no ghosts. **Decision: heavy model, thresholds 0.5** ([ADR 0009](decisions/0009-pose-model.md)). Remaining gaps are left to the model through the `valid` feature; browser speed is checked in M5-02.

   After re-extracting everything with the heavy model (pose QA, 2026-11-03), poses are on the annotated person in 88.8% of CAUCAFall and 92.3% of LE2i box frames, with 0.8% and 0.2% ghosts. Around the fall onsets: CAUCAFall 84% / 90% / 91% on person (before / descent / floor), LE2i 98% / 96% / 95%. Six of 146 falls have under 50% coverage during the descent: `caucafall/s08/fall_forward`, `s08/fall_left`, `s08/fall_right`, `s06/fall_left` (no pose at all on the floor, even with the heavy model), `le2i/coffee_room_02/video_54` and `le2i/home_01/video_15`. They stay in the data: the live system will meet the same situations.

8. **The replay false alarms came from people walking out of shot under the camera, not from the activities themselves.** First baseline runs (2026-11-03, `runs/20261103-2131*`) raised false alerts in 7–9 of the 12 replay ADL clips and missed 3–6 of 12 replay falls. Alert diagnostics and frame checks showed:
   - every inspected false alert fired as the person left the frame under the high-mounted camera: a large body cut off by the bottom edge, lying sideways along it and dropping fast, then disappearing;
   - the missed falls (`*_1` clips) happen about 4 s in, right after the person has walked in from under the camera. Frame checks (corrected 2026-11-03, `runs/20261103-215*`) show the fall itself *is* fully in view, on the far mat. But from this steep overhead camera, falling forward or backward away from the camera moves the body *up* the image and stretches it, while the training cameras (CAUCAFall, LE2i) show falls as the hips dropping *down* the image. This is a viewpoint gap in the training data, not a pose or gating problem;
   - one run alerted on windows with no pose at all (score 0.47 with a low threshold).

   Kept (FeatureSpec v2, training and product alike): a window with fewer than 50% valid frames is not scored (score 0, never an alert) and not trained on.

   Tried and rejected on validation: also requiring 6 of 8 core joints *visible (≥ 0.5) inside* the image. MediaPipe reports low visibility for people lying down, so the rule discarded the lying part of real falls: 40% of CAUCAFall training windows became unusable, CAUCAFall validation AP fell from 0.86 to 0.69, and CAUCAFall test falls caught fell from 9/10 to 7/10. The check is now off by default; `mixed_tcn_inframe` tests the in-frame part without the visibility requirement. Replay results are not used to choose between these variants (they stay a test set).

   Added (alert policy, 2026-11-03): **confirmation before alerting**. When the start condition is met, the alert waits `confirm_s` = 1.5 s and is dropped if the person walks out of the picture meanwhile (no detection for 0.5 s, last seen with a shoulder or hip within 5% of the image border). After a real fall the person is still in view; someone walking out under the camera is not. A person lost in the middle of the image (as MediaPipe often loses people lying on the floor) does not cancel the alert. The cost is 1.5 s more delay. The rule and its values were chosen from the failure analysis above and fixed before measuring them; replay was not used to tune them. Re-scoring the saved `runs/20261103-215*` scores with it (presets not re-fitted): public validation and test results unchanged except one mix25 validation fall that moved past the 4 s match window; replay ADL false alerts went from 4–6 of 12 clips to 0 for caucafall, mix25 and mixed; replay falls unchanged (7/12). The five remaining misses are the `*_1` falls above.

## Splits

Committed in `configs/splits/`. CAUCAFall: train S03, S04, S06–S09; val S05, S10; test S01, S02 (seed 42). LE2i: stratified by fall / no fall, 78 / 26 / 26 clips. Replay: all test.

## Lessons from the v2 report (Final_project_report.pdf, 17 May 2026)

- **Baseline to beat.** v2's locked profile (TCN, CAUCAFall + 25% balanced LE2i, OP2) scored 20/24 on the replay clips with a validation-fitted policy, and 23/24 (TP 12, TN 11, FP 1, FN 0) after a motion gate (`min_mean_motion_high = 0.18`) chosen on those same clips. v3 aims for ≥ 23/24 without any tuning on the replay clips (PLAN.md §8).
- **Hard negatives.** v2's last false alarm was `corridor_squat_2` (a fast squat). Squats, kneeling, sitting quickly and lying down are the ADL cases to watch, and the case for recording more ADL footage (finding 2).
- **Pose quality matters as much as the model.** v2 recovered CAUCAFall poses by cropping each frame to the dataset's person box before MediaPipe ("c2_bbox"). v3 does not do this: the live system has no boxes, so training on cropped poses would create a training/production mismatch. v3 instead uses the heavy pose model on full frames (ADR 0009). If the remaining gaps (subject S08) turn out to cost recall, the consistent fix is a person detector run in both training and the browser, not dataset boxes.
- **Mixing datasets.** v2 found that naive LE2i pretraining hurt, and that a capped, class-balanced LE2i share (mix25) worked best. `configs/experiments/mix25_tcn.yaml` reproduces that protocol; the other configs test CAUCAFall only, LE2i only, and an uncapped mix.
- **Splits are not the same as v2's.** v2 used 8/1/1 CAUCAFall subjects (10 test videos); v3 uses 6/2/2 (20 test videos) for a less noisy test estimate at the cost of training data. v2 and v3 CAUCAFall test numbers are therefore not directly comparable; the replay clips are the common yardstick.
- **Small numbers.** As in v2, results come with 95% Wilson intervals (for 23/24 that is 79.8%–99.3%), and run reports show raw counts.
- **Latency.** v2 measured 4.3 ms mean for the model step but occasional 3.3 s request stalls in the HTTP endpoint; v3's streaming API (M4) is benchmarked for p95 and worst case.
