"""The API with a real ONNX bundle (``sg-ml make-test-bundle`` writes the fixture)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from safe_guard_api.app import create_app

from .conftest import frames, login, settings_for

FIXTURE = Path(__file__).parent / "fixtures" / "bundle"

pytestmark = pytest.mark.skipif(
    not (FIXTURE / "bundle.yaml").is_file(), reason="run `sg-ml make-test-bundle` first"
)


def test_serves_the_onnx_bundle(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    app = create_app(settings_for(tmp_path, model_bundle_path=FIXTURE))  # checks golden outputs
    with TestClient(app) as client:
        assert client.get("/api/health").json()["model_version"].startswith("test-fixture-")
        login(client)
        sid = client.post("/api/sessions", json={"width": 640, "height": 480}).json()["session_id"]
        with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
            ws.receive_json()
            ws.send_json({"type": "frames", "v": 1, "frames": frames(0, 3.0, 0.5)})
            msg = ws.receive_json()
            assert msg["type"] == "status"
            assert 0.0 <= msg["p"] <= 1.0
