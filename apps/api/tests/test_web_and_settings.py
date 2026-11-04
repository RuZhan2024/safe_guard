from __future__ import annotations

from pathlib import Path

import pytest

from safe_guard_api.settings import Settings

from .conftest import make_client


def test_serves_the_built_web_app(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "main-abc123.js").write_text("console.log(1)")
    (dist / "mediapipe").mkdir()
    (dist / "mediapipe" / "x.wasm").write_bytes(b"\0asm")
    (tmp_path / "secret.txt").write_text("no")
    with make_client(tmp_path, web_dist=dist) as c:
        assert c.get("/").text == "<html>app</html>"
        assert c.get("/events/3").text == "<html>app</html>"  # client-side route
        js = c.get("/assets/main-abc123.js")
        assert "immutable" in js.headers["cache-control"]
        assert js.headers["content-type"].startswith("text/javascript")
        assert c.get("/mediapipe/x.wasm").headers["content-type"] == "application/wasm"
        assert c.get("/../secret.txt").text != "no"
        assert c.get("/api/nope").status_code == 404
        assert c.get("/api/health").json()["status"] == "ok"


def _settings(**kw: object) -> Settings:
    return Settings.model_validate({"env": "production", **kw})


def test_database_url_driver_is_added() -> None:
    for url, expected in [
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("sqlite:///x.db", "sqlite:///x.db"),
    ]:
        assert (
            Settings.model_validate({"env": "test", "database_url": url}).database_url == expected
        )


def test_production_needs_secrets() -> None:
    with pytest.raises(ValueError, match="SG_SECRET_KEY"):
        _settings(secret_key="change-me", admin_password="x" * 12)
    with pytest.raises(ValueError, match="SG_ADMIN_PASSWORD"):
        _settings(secret_key="k" * 40, admin_password="")
    s = _settings(secret_key="k" * 40, admin_password="x" * 12)
    assert s.cookie_secure
    assert s.json_logs
    assert not _settings(
        secret_key="k" * 40, admin_password="x" * 12, secure_cookies=False
    ).cookie_secure
