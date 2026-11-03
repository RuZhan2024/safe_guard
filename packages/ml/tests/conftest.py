from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from safe_guard_ml.video import VideoInfo


@pytest.fixture
def fake_probe() -> Callable[[Path], VideoInfo]:
    """Probe that reads ``<video>.meta`` (``fps frames w h``) instead of opening a video."""

    def probe(path: Path) -> VideoInfo:
        meta = path.with_name(path.name + ".meta")
        fps, n, w, h = (
            meta.read_text(encoding="utf-8").split()
            if meta.exists()
            else ("20", "200", "720", "480")
        )
        return VideoInfo(fps=float(fps), n_frames=int(n), width=int(w), height=int(h))

    return probe


def write_video_stub(path: Path, fps: float = 20, n_frames: int = 200, w: int = 720, h: int = 480):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    path.with_name(path.name + ".meta").write_text(f"{fps} {n_frames} {w} {h}")
