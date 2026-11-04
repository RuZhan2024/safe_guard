from __future__ import annotations

from fastapi import APIRouter

import safe_guard_api
from safe_guard_api.deps import CurrentUser, State
from safe_guard_api.schemas import (
    FeatureSpecOut,
    GateOut,
    Health,
    ModelInfo,
    PoseModelOut,
    PresetOut,
)

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health(state: State) -> Health:
    return Health(
        status="ok", version=safe_guard_api.__version__, model_version=state.model_version
    )


@router.get("/model")
def model_info(_user: CurrentUser, state: State) -> ModelInfo:
    m = state.bundle.manifest
    p = state.bundle.policy()
    return ModelInfo(
        name=m.name,
        version=m.version,
        created_utc=m.created_utc,
        ensemble=m.members_name is not None,
        preset=m.default_preset,
        policy=PresetOut(**p.model_dump(exclude={"reset_gap_s"})),
        features=FeatureSpecOut(
            rate_hz=m.features.rate_hz,
            window_s=m.features.window_s,
            stride_s=m.features.stride_s,
            joints=list(m.features.joints),
        ),
        pose_model=PoseModelOut(**m.pose_model.model_dump()),
        gates=[GateOut(**g.model_dump()) for g in m.gates],
        accepted_failed_gates=m.accepted_failed_gates,
        runtime_metrics=m.runtime_metrics,
    )
