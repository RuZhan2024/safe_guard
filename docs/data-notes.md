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

## Splits

Committed in `configs/splits/`. CAUCAFall: train S03, S04, S06–S09; val S05, S10; test S01, S02 (seed 42). LE2i: stratified by fall / no fall, 78 / 26 / 26 clips. Replay: all test.
