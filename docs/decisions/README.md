# Architecture Decision Records

One file per significant decision. Status is one of **Proposed**, **Accepted**, **Superseded by NNNN**.
To change a decision, add a new ADR that supersedes the old one rather than editing history.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-authentication.md) | Single admin login with a cookie session | Proposed |
| [0002](0002-database.md) | SQLAlchemy; SQLite locally, Postgres in the cloud | Proposed |
| [0003](0003-datasets.md) | CAUCAFall + LE2i for training; MUVIM optional | Proposed |
| [0004](0004-training-hardware.md) | PyTorch CPU by default, CUDA optional | Accepted (CPU) |
| [0005](0005-deploy-target.md) | Render for API, web and Postgres | Proposed |
| [0006](0006-model-architectures.md) | TCN first; ST-GCN later as a comparison | Proposed |
| [0007](0007-large-files.md) | Git LFS for model bundles and replay clips | Proposed |
| [0008](0008-windowing.md) | 2.0 s windows at 25 Hz, 0.25 s stride (starting point) | Proposed |
| [0009](0009-pose-model.md) | MediaPipe Pose Landmarker heavy, confidence 0.5 | Accepted |

"Proposed" decisions are the defaults from `docs/PLAN.md` §10. They become **Accepted** once confirmed.
