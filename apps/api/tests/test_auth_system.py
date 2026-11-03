from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from .conftest import PASSWORD, login, make_client


def test_health_is_public(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["model_version"] == "test-fixture-0.0.1"


def test_routes_need_login(client: TestClient) -> None:
    for method, path in [
        ("get", "/api/model"),
        ("get", "/api/events"),
        ("get", "/api/settings"),
        ("get", "/api/caregivers"),
        ("post", "/api/sessions"),
        ("get", "/api/auth/me"),
    ]:
        assert getattr(client, method)(path).status_code == 401, path


def test_login_logout(client: TestClient) -> None:
    bad = client.post("/api/auth/login", json={"email": "admin@example.com", "password": "nope"})
    assert bad.status_code == 401
    cookie = login(client)
    assert client.get("/api/auth/me").json() == {"email": "admin@example.com"}
    info = client.get("/api/model").json()
    assert info["preset"] == "balanced"
    assert info["policy"]["confirm_s"] == 0.5
    assert client.post("/api/auth/logout").status_code == 204
    client.cookies.set("sg_session", cookie)  # an old cookie no longer works
    assert client.get("/api/auth/me").status_code == 401


def test_login_is_rate_limited(tmp_path: Path) -> None:
    with make_client(tmp_path, login_attempts_per_minute=3) as c:
        codes = [
            c.post(
                "/api/auth/login", json={"email": "admin@example.com", "password": "x"}
            ).status_code
            for _ in range(4)
        ]
        assert codes == [401, 401, 401, 429]
        ok = c.post("/api/auth/login", json={"email": "admin@example.com", "password": PASSWORD})
        assert ok.status_code == 429  # still blocked within the window


def test_tampered_cookie_is_rejected(client: TestClient) -> None:
    cookie = login(client)
    client.cookies.set("sg_session", cookie[:-2] + "xx")
    assert client.get("/api/auth/me").status_code == 401


def test_settings_and_caregivers(client: TestClient) -> None:
    login(client)
    s = client.get("/api/settings").json()
    assert s == {"notifications_enabled": True, "telegram_configured": True, "preset": "balanced"}
    assert (
        client.put("/api/settings", json={"notifications_enabled": False}).json()[
            "notifications_enabled"
        ]
        is False
    )
    r = client.post("/api/caregivers", json={"name": "Ann", "telegram_chat_id": "12345"})
    assert r.status_code == 201
    cid = r.json()["id"]
    assert (
        client.post(
            "/api/caregivers", json={"name": "x", "telegram_chat_id": "bad id!"}
        ).status_code
        == 422
    )
    assert (
        client.patch(f"/api/caregivers/{cid}", json={"enabled": False}).json()["enabled"] is False
    )
    assert [c["name"] for c in client.get("/api/caregivers").json()] == ["Ann"]
    assert client.delete(f"/api/caregivers/{cid}").status_code == 204
    assert client.get("/api/caregivers").json() == []


def test_openapi_schema(client: TestClient) -> None:
    paths = client.get("/api/openapi.json").json()["paths"]
    assert "/api/events/{event_id}/skeleton" in paths
    assert "/api/sessions" in paths
