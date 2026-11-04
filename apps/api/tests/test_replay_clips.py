from __future__ import annotations

from pathlib import Path

from .conftest import login, make_client


def _clips(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "clips"
    (root / "kitchen").mkdir(parents=True)
    (root / "kitchen_adl").mkdir()
    (root / "kitchen" / "kitchen_back_2.mp4").write_bytes(b"\x00" * 1000)
    (root / "kitchen_adl" / "kitchen_walk_1.mp4").write_bytes(b"\x01" * 10)
    (root / "notes.txt").write_text("not a video")
    cfg = tmp_path / "replay.yaml"
    cfg.write_text(
        "clips:\n"
        "  - {path: kitchen/kitchen_back_2.mp4, environment: kitchen, label: fall}\n"
        "  - {path: kitchen_adl/kitchen_walk_1.mp4, environment: kitchen, label: adl}\n"
    )
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    return root, cfg


def test_lists_and_streams_recorded_clips(tmp_path: Path) -> None:
    root, cfg = _clips(tmp_path)
    with make_client(tmp_path, replay_clips_dir=root, replay_clips_config=cfg) as c:
        assert c.get("/api/replay-clips").status_code == 401
        login(c)
        clips = c.get("/api/replay-clips").json()
        assert [(x["id"], x["label"]) for x in clips] == [
            ("kitchen/kitchen_back_2.mp4", "fall"),
            ("kitchen_adl/kitchen_walk_1.mp4", "adl"),
        ]
        r = c.get(clips[0]["url"])
        assert r.status_code == 200
        assert r.headers["content-type"] == "video/mp4"
        assert len(r.content) == 1000
        part = c.get(clips[0]["url"], headers={"Range": "bytes=0-99"})
        assert part.status_code == 206  # seeking in the video element needs ranges
        assert len(part.content) == 100
        for bad in ("../secret.mp4", "notes.txt", "kitchen/missing.mp4", "%2e%2e/secret.mp4"):
            assert c.get(f"/api/replay-clips/{bad}").status_code == 404, bad


def test_no_clips_folder(tmp_path: Path) -> None:
    with make_client(tmp_path, replay_clips_dir=tmp_path / "none") as c:
        login(c)
        assert c.get("/api/replay-clips").json() == []
