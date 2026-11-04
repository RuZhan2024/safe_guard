from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from .conftest import FakeNotifier, frames, login, make_client


def _session(client: TestClient) -> str:
    r = client.post("/api/sessions", json={"source": "replay", "width": 640, "height": 480})
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def _send(ws: Any, batch: list[dict[str, Any]], chunk: int = 25) -> list[dict[str, Any]]:
    """Send frames in chunks; collect replies until each chunk's are in (ping as a marker)."""
    got: list[dict[str, Any]] = []
    for i in range(0, len(batch), chunk):
        ws.send_json({"type": "frames", "v": 1, "frames": batch[i : i + chunk]})
        ws.send_json({"type": "ping", "v": 1})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "pong":
                break
            got.append(msg)
    return got


def _drain(ws: Any) -> None:
    while True:
        ws.receive_json()


def _fall_stream() -> list[dict[str, Any]]:
    return (
        frames(0, 3.0, 0.5)  # standing
        + frames(3000, 0.5, (0.5, 0.85))  # falling
        + frames(3500, 4.0, 0.85)  # lying
    )


def test_ws_requires_login_and_known_session(client: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect) as exc,
        client.websocket_connect("/api/sessions/x/stream"),
    ):
        pass
    assert exc.value.code == 4401
    login(client)
    with (
        pytest.raises(WebSocketDisconnect) as exc,
        client.websocket_connect("/api/sessions/nope/stream"),
    ):
        pass
    assert exc.value.code == 4404


def test_fall_creates_event_clip_and_notification(
    client: TestClient, notifier: FakeNotifier
) -> None:
    login(client)
    client.post("/api/caregivers", json={"name": "Ann", "telegram_chat_id": "42"})
    sid = _session(client)
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert hello["preset"] == "balanced"
        msgs = _send(ws, _fall_stream())
    statuses = [m for m in msgs if m["type"] == "status"]
    events = [m for m in msgs if m["type"] == "event"]
    assert statuses[0]["state"] == "normal"
    assert all(s["spread"] == 0.0 for s in statuses)  # a single model
    assert any(s["state"] == "fall" and s["event_id"] for s in statuses)
    assert [e["phase"] for e in events] == ["started", "ended"]
    event_id = events[0]["event_id"]
    assert 3.0 < events[0]["stream_t_s"] < 6.0

    ev = client.get(f"/api/events/{event_id}").json()
    assert ev["review_status"] == "unreviewed"
    assert ev["ended_at"] is not None
    skel = client.get(f"/api/events/{event_id}/skeleton").json()
    assert skel["complete"] is True  # 1 s before and after the alert were streamed
    assert 40 <= len(skel["frames"]) <= 60
    assert len(skel["frames"][0]["landmarks"]) == 33

    deadline = time.monotonic() + 3
    while not notifier.sent and time.monotonic() < deadline:
        time.sleep(0.02)
    assert notifier.sent
    assert notifier.sent[0][0] == "42"
    assert f"event #{event_id}" in notifier.sent[0][1]

    r = client.patch(
        f"/api/events/{event_id}", json={"review_status": "confirmed", "review_note": "ok"}
    )
    assert r.json()["review_status"] == "confirmed"
    page = client.get("/api/events", params={"review_status": "confirmed"}).json()
    assert page["total"] == 1


def test_no_event_while_standing(client: TestClient) -> None:
    login(client)
    sid = _session(client)
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.receive_json()
        msgs = _send(ws, frames(0, 5.0, 0.5))
    assert all(m["type"] == "status" and m["state"] == "normal" for m in msgs)
    assert len(msgs) == 12  # last frame at 4.96 s: windows end at 2.0, 2.25, ..., 4.75 s
    assert client.get("/api/events").json()["total"] == 0


def test_malformed_messages_keep_the_stream_open(client: TestClient) -> None:
    login(client)
    sid = _session(client)
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.receive_json()
        ws.send_text("not json")
        assert ws.receive_json()["code"] == "bad_json"
        ws.send_json({"type": "frames", "frames": [{"t_ms": 1, "landmarks": [[0, 0]]}]})
        assert ws.receive_json()["code"] == "bad_frame"
        ws.send_json({"type": "dance"})
        assert ws.receive_json()["code"] == "bad_message"
        assert _send(ws, frames(0, 2.5, 0.5))  # still scoring


def test_reconnect_resumes_and_replaces(client: TestClient) -> None:
    login(client)
    sid = _session(client)
    stream = _fall_stream()
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.receive_json()
        first = _send(ws, stream[:75])  # standing only
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.receive_json()
        second = _send(ws, stream[75:])
    assert all(m.get("state") == "normal" for m in first)
    assert any(m["type"] == "event" for m in second)  # state carried across the reconnect

    with client.websocket_connect(f"/api/sessions/{sid}/stream") as old:
        old.receive_json()
        with client.websocket_connect(f"/api/sessions/{sid}/stream") as new:
            new.receive_json()
            old.send_json({"type": "ping", "v": 1})
            with pytest.raises(WebSocketDisconnect) as exc:
                _drain(old)
            assert exc.value.code == 4409


def test_closing_a_session_raises_a_pending_alert(client: TestClient) -> None:
    login(client)
    sid = _session(client)
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.receive_json()
        # the stream stops right after the fall: the alert is still waiting for confirmation
        _send(ws, frames(0, 3.0, 0.5) + frames(3000, 0.5, (0.5, 0.85)) + frames(3500, 0.25, 0.85))
    assert client.get("/api/events").json()["total"] == 0
    closed = client.delete(f"/api/sessions/{sid}")
    assert closed.status_code == 200
    page = client.get("/api/events").json()
    assert page["total"] == 1
    assert closed.json() == {"event_ids": [page["items"][0]["id"]]}
    skel = client.get(f"/api/events/{page['items'][0]['id']}/skeleton").json()
    assert skel["complete"] is False
    assert client.delete(f"/api/sessions/{sid}").status_code == 404


def test_session_limit(tmp_path: Path) -> None:
    with make_client(tmp_path, max_sessions=1) as c:
        login(c)
        _session(c)
        r = c.post("/api/sessions", json={"width": 640, "height": 480})
        assert r.status_code == 503
