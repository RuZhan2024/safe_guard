"""API test fixtures: a bundle with a stand-in model, so tests need no ONNX file."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from safe_guard_api.app import create_app
from safe_guard_api.settings import Settings
from safe_guard_core.bundle import (
    BundleManifest,
    ModelBundle,
    PoseModelRef,
    Provenance,
    sha256_file,
)
from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import PolicyConfig
from safe_guard_core.poses import NUM_LANDMARKS

SPEC = FeatureSpec()
HIP_VY = SPEC.feature_names().index("vel_y_23")
POLICY = PolicyConfig(
    ema_alpha=1.0, enter_threshold=0.8, exit_threshold=0.7, k=1, n=1, cooldown_s=30, confirm_s=0.5
)
PASSWORD = "correct horse"


def stand_in(_bundle: ModelBundle):
    """Fall probability from the peak downward hip speed in the window."""

    def predict(x: np.ndarray) -> float:
        return 0.95 if x[:, HIP_VY].max() > 1.0 else 0.05

    return predict


def make_bundle(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.onnx").write_bytes(b"stand-in")
    BundleManifest(
        name="test-fixture",
        version="0.0.1",
        created_utc="2026-11-03T00:00:00+00:00",
        model_sha256=sha256_file(folder / "model.onnx"),
        opset=18,
        features=SPEC,
        pose_model=PoseModelRef(name="pose", version=1, sha256="a" * 64, url="https://x"),
        temperature=1.0,
        presets={"balanced": POLICY},
        provenance=Provenance(run="test", experiment="test"),
    ).write(folder)
    return folder


class FakeNotifier:
    def __init__(self, delay_s: float = 0.0, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.sent: list[tuple[str, str]] = []

    async def send(self, chat_id: str, text: str) -> None:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("telegram is down")
        self.sent.append((chat_id, text))


def settings_for(tmp_path: Path, **over: object) -> Settings:
    base: dict[str, object] = {
        "env": "test",
        "log_json": False,
        "database_url": f"sqlite:///{(tmp_path / 'db.sqlite3').as_posix()}",
        "model_bundle_path": make_bundle(tmp_path / "bundle"),
        "secret_key": "test-secret",
        "admin_email": "admin@example.com",
        "admin_password": PASSWORD,
        "event_pre_s": 1.0,
        "event_post_s": 1.0,
        "notification_poll_s": 0.05,
        "notification_timeout_s": 0.5,
    }
    base.update(over)
    return Settings.model_validate(base)


def make_client(tmp_path: Path, notifier: FakeNotifier | None = None, **over: object) -> TestClient:
    app = create_app(settings_for(tmp_path, **over), predictor_factory=stand_in, notifier=notifier)
    return TestClient(app)


def login(client: TestClient) -> str:
    r = client.post("/api/auth/login", json={"email": "admin@example.com", "password": PASSWORD})
    assert r.status_code == 200, r.text
    return r.cookies["sg_session"]


@pytest.fixture
def notifier() -> FakeNotifier:
    return FakeNotifier()


@pytest.fixture
def client(tmp_path: Path, notifier: FakeNotifier) -> Iterator[TestClient]:
    with make_client(tmp_path, notifier) as c:
        yield c


def pose(hip_y: float) -> list[list[float]]:
    """A standing (hip_y ~ 0.5) or fallen (hip_y ~ 0.85) skeleton in image coordinates."""
    lm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    lm[:, 0] = 0.5
    lm[:, 1] = hip_y - 0.2  # upper body above the hips
    for j in (23, 24, 25, 26, 27, 28):  # hips, knees, ankles
        lm[j, 1] = hip_y + (0.0 if j in (23, 24) else 0.1 if j in (25, 26) else 0.2)
    lm[11, 0], lm[12, 0] = 0.45, 0.55
    lm[23, 0], lm[24, 0] = 0.47, 0.53
    return lm.tolist()


def frames(
    start_ms: int, seconds: float, hip_y: float | tuple[float, float], fps: float = 25
) -> list[dict[str, Any]]:
    """Frames over ``seconds``; ``hip_y`` constant or moving linearly from a to b."""
    a, b = hip_y if isinstance(hip_y, tuple) else (hip_y, hip_y)
    n = round(seconds * fps)
    return [
        {
            "t_ms": start_ms + round(i * 1000 / fps),
            "landmarks": pose(a + (b - a) * i / max(n - 1, 1)),
            "visibility": [0.9] * NUM_LANDMARKS,
        }
        for i in range(n)
    ]
