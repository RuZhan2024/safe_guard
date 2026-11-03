# Architecture

This page describes the system as built. Design rationale is in [PLAN.md](PLAN.md) and the [ADRs](decisions/).

## Overview

```
                         ┌──────────────── ML (offline) ─────────────────┐
 data/raw ─► ingest ─► extract poses ─► split ─► train ─► calibrate ─► fit policy ─► evaluate ─► export
                │            │                                                                  │
                └── clip index (labels in seconds)                                    models/<bundle>/
                                                                                       model.onnx
                                                                                       bundle.yaml
                         ┌──────────────── Product (online) ─────────────┘
 Browser                                    API
 camera / clip ─► PoseLandmarker ─► WS frames ─► SessionPipeline ─────────► status over WS
                 (Web Worker)                    buffer → resample → features
                                                 → ONNX → AlertPolicy
                                                 └─► Event (DB) ─► outbox ─► Telegram
```

## Packages and dependency direction

```
safe_guard_api ──► safe_guard_core ◄── safe_guard_ml
```

- `safe_guard_core` depends on numpy, pydantic and PyYAML only (ONNX Runtime as an optional extra). It must never import from `safe_guard_ml` or `safe_guard_api`.
- `safe_guard_ml` adds pose extraction (MediaPipe), data handling and training (PyTorch).
- `safe_guard_api` adds FastAPI, SQLAlchemy and notifications, and never depends on PyTorch.
- `apps/web` talks to the API only through the HTTP/WebSocket contract; its TypeScript types are generated from the API's OpenAPI schema.

## The model bundle

The only contract between the ML pipeline and the product. A bundle folder contains `model.onnx`, `bundle.yaml` (input spec, preprocessing, pose-model hash, temperature, alert-policy presets, metrics, provenance) and `MODEL_CARD.md`. The schema is defined in `safe_guard_core.bundle` (M3-01).

## Status

| Component | State |
|---|---|
| Workspace, tooling, CI | M0 |
| Data pipeline | not started (M1) |
| Core runtime and model | not started (M2–M3) |
| API | not started (M4) |
| Web | skeleton only (M5) |
