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
6. **Replay fall times are missing.** The 12 replay fall clips have no start and end times yet, so the index currently holds only the 12 ADL clips. Task M1-06: fill in `fall_start_s` and `fall_end_s` in `configs/datasets/replay.yaml`.

7. **MediaPipe often loses people lying on the floor in CAUCAFall.** Pose extraction (MediaPipe Pose Landmarker full, 2026-11-03) detected a person in 87% of CAUCAFall frames, 89% of LE2i and 74% of replay frames. Around the fall onset (1 s before to 2 s after), 9 of 50 CAUCAFall falls and 7 of 96 LE2i falls have under 70% detection; `caucafall/s08/fall_forward` has none at all. Spot checks show a different cause per dataset:
   - CAUCAFall: the person is clearly visible lying on the floor, but the overhead, wide-angle camera view defeats the pose model. This hits exactly the moments that matter.
   - Replay corridor clips: the person is mostly far away or out of frame, which is harmless.

   Because the browser uses the same model, the product sees the same gaps. A comparison of pose settings, checked against the datasets' person boxes, showed that lowering thresholds mostly adds "ghost" skeletons fitted to furniture, while the `heavy` model at the default thresholds raises on-person coverage of the worst clips from 40% to 65% (descent) and 17% to 52% (floor) with no ghosts. **Decision: heavy model, thresholds 0.5** ([ADR 0009](decisions/0009-pose-model.md)). Remaining gaps are left to the model through the `valid` feature; browser speed is checked in M5-02.

   After re-extracting everything with the heavy model (pose QA, 2026-11-03), poses are on the annotated person in 88.8% of CAUCAFall and 92.3% of LE2i box frames, with 0.8% and 0.2% ghosts. Around the fall onsets: CAUCAFall 84% / 90% / 91% on person (before / descent / floor), LE2i 98% / 96% / 95%. Six of 146 falls have under 50% coverage during the descent: `caucafall/s08/fall_forward`, `s08/fall_left`, `s08/fall_right`, `s06/fall_left` (no pose at all on the floor, even with the heavy model), `le2i/coffee_room_02/video_54` and `le2i/home_01/video_15`. They stay in the data: the live system will meet the same situations.

## Splits

Committed in `configs/splits/`. CAUCAFall: train S03, S04, S06–S09; val S05, S10; test S01, S02 (seed 42). LE2i: stratified by fall / no fall, 78 / 26 / 26 clips. Replay: all test.
