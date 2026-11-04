"""Request and response bodies (the OpenAPI contract with the web app)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from safe_guard_api.models import ReviewStatus


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    model_version: str


class LoginIn(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


class Me(BaseModel):
    email: str


class PresetOut(BaseModel):
    ema_alpha: float
    enter_threshold: float
    exit_threshold: float
    k: int
    n: int
    cooldown_s: float
    confirm_s: float
    max_spread: float | None = None


class GateOut(BaseModel):
    name: str
    passed: bool
    detail: str


class PoseModelOut(BaseModel):
    name: str
    version: int
    sha256: str
    url: str


class FeatureSpecOut(BaseModel):
    rate_hz: float
    window_s: float
    stride_s: float
    joints: list[int]


class ModelInfo(BaseModel):
    name: str
    version: str
    created_utc: str
    ensemble: bool = Field(description="An ensemble: status messages report its members' spread")
    preset: str
    policy: PresetOut
    features: FeatureSpecOut
    pose_model: PoseModelOut
    gates: list[GateOut]
    accepted_failed_gates: str | None
    runtime_metrics: dict[str, dict[str, float | int | None]]


class SessionIn(BaseModel):
    source: Literal["live", "replay"] = "live"
    width: int = Field(gt=0, le=10000, description="Frame width in pixels")
    height: int = Field(gt=0, le=10000, description="Frame height in pixels")


class SessionOut(BaseModel):
    session_id: str
    stream_path: str
    model_version: str
    window_s: float
    stride_s: float


class SessionClosed(BaseModel):
    event_ids: list[int] = Field(
        description="Every fall event of the session, including one raised when it closed"
    )


class EventOut(_Out):
    id: int
    session_id: str
    source: str
    started_at: datetime
    ended_at: datetime | None
    stream_start_s: float
    peak: float
    model_version: str
    preset: str
    review_status: ReviewStatus
    review_note: str | None
    reviewed_at: datetime | None


class EventPage(BaseModel):
    items: list[EventOut]
    total: int


class EventReview(BaseModel):
    review_status: ReviewStatus
    review_note: str | None = Field(default=None, max_length=2000)


class SkeletonFrame(BaseModel):
    t_ms: int
    landmarks: list[list[float]] | None
    visibility: list[float] | None


class Skeleton(BaseModel):
    event_id: int
    complete: bool
    stream_start_s: float
    connections: list[tuple[int, int]]
    frames: list[SkeletonFrame]


class SettingsOut(BaseModel):
    notifications_enabled: bool
    telegram_configured: bool
    preset: str = Field(description="Fixed alert preset (not user-adjustable)")


class SettingsIn(BaseModel):
    notifications_enabled: bool


class CaregiverIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    telegram_chat_id: str = Field(min_length=1, max_length=64, pattern=r"^-?[0-9A-Za-z_@]+$")
    enabled: bool = True


class CaregiverPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    telegram_chat_id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^-?[0-9A-Za-z_@]+$"
    )
    enabled: bool | None = None


class CaregiverOut(_Out):
    id: int
    name: str
    telegram_chat_id: str
    enabled: bool
    created_at: datetime


class ReplayClip(BaseModel):
    id: str = Field(description="Path inside the clips folder, e.g. kitchen/kitchen_back_2.mp4")
    name: str
    label: Literal["fall", "adl", "unknown"]
    environment: str | None
    url: str


class TestResult(BaseModel):
    caregiver_id: int
    ok: bool
    error: str | None = None
