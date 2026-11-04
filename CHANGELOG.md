# Changelog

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
