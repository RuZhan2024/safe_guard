# Changelog

## 3.0.0-rc.2 (2026-11-04)

- **Model:** `safe-guard-3.0.0-rc.2` (`mixed_tcn_ens`), a seed ensemble of three
  `mixed_tcn` models exported as one ONNX graph. Validation AP 0.971 and 46/46 clips
  (single seeds: 0.960 ± 0.016, 45.3); CAUCAFall test 10/10 falls; LE2i test 16/19;
  replay 18/24 (4 falls away from the overhead camera missed, 2 false alerts while lying
  down). Promoted with the replay gate not met; see the model card and
  docs/experiments.md.
- **Uncertainty:** the ensemble's members' spread is sent with every status message and
  shown on the Monitor page as "model agreement" (replaces v2's MC dropout). The alert
  policy can require agreement (`max_spread`); on validation it did not help, so it is off.
- **Monitor page:** the status badge needs two windows in a row before it shows "watch" or
  goes back to "normal" (a fall alert still shows at once).
- **ML tooling:** `sg-ml train --seed`, `sg-ml compare-runs`, `sg-ml ensemble`, person-box
  crop pose extraction (`extract-poses --crop`, evaluated and not adopted), frame-centred
  feature options (evaluated and not adopted).

## 3.0.0-rc.1 (2026-11-04)

First release candidate of the v3 rebuild.

- **ML pipeline:** dataset adapters (CAUCAFall, LE2i, own replay clips), MediaPipe Pose
  Landmarker heavy extraction with pose QA, subject-grouped splits, a temporal CNN trained
  on CAUCAFall + LE2i, temperature calibration, alert-policy fitting on validation, event
  metrics with Wilson intervals, ONNX export with a parity check, model cards and gated
  promotion.
- **Model:** `safe-guard-3.0.0-rc.1` (`mixed_tcn`): CAUCAFall test 10/10 falls; replay
  19/24 clips (4 falls away from the overhead camera missed, 1 false alert). Promoted
  with the replay gate not met; see the model card.
- **API:** single admin login, monitoring sessions over a WebSocket, events with skeleton
  clips and review, caregivers and Telegram notifications through an outbox, Postgres or
  SQLite with migrations.
- **Web app:** live camera or recorded clips with in-browser pose estimation, skeleton
  overlay, status and probability timeline, run-all replay scoring, event review with a
  skeleton player, settings.
- **Deployment:** one Docker image (API + web app), `compose.yaml`, Render blueprint.
