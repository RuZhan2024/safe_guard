"""Notification delivery never affects scoring (M4-10 fault injection)."""

from __future__ import annotations

import time
from pathlib import Path

from sqlalchemy import select

from safe_guard_api.models import Notification

from .conftest import FakeNotifier, login, make_client
from .test_stream import _fall_stream, _send, _session


def _run_fall(tmp_path: Path, notifier: FakeNotifier) -> tuple[float, list[Notification]]:
    with make_client(tmp_path, notifier, notification_timeout_s=0.3) as c:
        login(c)
        c.post("/api/caregivers", json={"name": "Ann", "telegram_chat_id": "42"})
        c.post("/api/caregivers", json={"name": "Bob", "telegram_chat_id": "43"})
        sid = _session(c)
        with c.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
            ws.receive_json()
            t0 = time.perf_counter()
            msgs = _send(ws, _fall_stream() + _fall_stream()[:0])
            elapsed = time.perf_counter() - t0
            assert any(m["type"] == "event" for m in msgs)
            # keep streaming while delivery is being retried
            more = _send(ws, [])
            assert more == []
        time.sleep(0.8)
        state = c.app.state.sg  # type: ignore[attr-defined]
        with state.db.session() as s:
            rows = list(s.scalars(select(Notification).order_by(Notification.id)))
    return elapsed, rows


def test_failing_telegram_does_not_slow_scoring(tmp_path: Path) -> None:
    slow = FakeNotifier(delay_s=5.0)  # hangs far longer than the timeout
    elapsed, rows = _run_fall(tmp_path / "slow", slow)
    assert elapsed < 2.0
    assert len(rows) == 2
    assert all(
        r.status == "pending" and r.attempts >= 1 and r.last_error == "timed out" for r in rows
    )

    broken = FakeNotifier(fail=True)
    elapsed, rows = _run_fall(tmp_path / "broken", broken)
    assert elapsed < 2.0
    assert all(r.last_error == "telegram is down" for r in rows)


def test_each_caregiver_is_notified_once(tmp_path: Path) -> None:
    ok = FakeNotifier()
    _elapsed, rows = _run_fall(tmp_path, ok)
    assert sorted(chat for chat, _ in ok.sent) == ["42", "43"]
    assert all(r.status == "sent" and r.attempts == 1 for r in rows)


def test_notifications_off(tmp_path: Path) -> None:
    ok = FakeNotifier()
    with make_client(tmp_path, ok) as c:
        login(c)
        c.post("/api/caregivers", json={"name": "Ann", "telegram_chat_id": "42"})
        c.put("/api/settings", json={"notifications_enabled": False})
        sid = _session(c)
        with c.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
            ws.receive_json()
            _send(ws, _fall_stream())
        time.sleep(0.3)
    assert ok.sent == []


def test_test_message(tmp_path: Path) -> None:
    ok = FakeNotifier()
    with make_client(tmp_path, ok) as c:
        login(c)
        c.post("/api/caregivers", json={"name": "Ann", "telegram_chat_id": "42"})
        r = c.post("/api/notifications/test")
        assert r.json() == [{"caregiver_id": 1, "ok": True, "error": None}]
    with make_client(tmp_path / "none", None) as c:
        login(c)
        assert c.post("/api/notifications/test").status_code == 409
