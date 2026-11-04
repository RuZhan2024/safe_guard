"""Recorded clips for the Monitor page's replay tab (task M5-06).

The clips stay on the server's disk and are streamed to logged-in users only; the browser
runs pose estimation on them exactly as on a camera. Labels come from the replay dataset
config used in evaluation, so the page can show the expected outcome.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from safe_guard_api.deps import CurrentUser, State
from safe_guard_api.schemas import ReplayClip
from safe_guard_api.settings import Settings

router = APIRouter(prefix="/api/replay-clips", tags=["replay"])

VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"}


def _labels(config: Path) -> dict[str, tuple[str, str | None]]:
    if not config.is_file():
        return {}
    raw: Any = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    out: dict[str, tuple[str, str | None]] = {}
    entries: list[Any] = raw.get("clips") or []
    for entry in entries:
        if isinstance(entry, dict) and "path" in entry:
            e: dict[str, Any] = entry  # pyright: ignore[reportUnknownVariableType]
            label = str(e.get("label", "unknown"))
            env = e.get("environment")
            out[str(e["path"])] = (
                label if label in ("fall", "adl") else "unknown",
                str(env) if env is not None else None,
            )
    return out


def available(settings: Settings) -> dict[str, ReplayClip]:
    root = settings.replay_clips_dir
    if not root.is_dir():
        return {}
    labels = _labels(settings.replay_clips_config)
    clips: dict[str, ReplayClip] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_TYPES:
            continue
        rel = path.relative_to(root).as_posix()
        label, env = labels.get(rel, ("unknown", None))
        clips[rel] = ReplayClip(
            id=rel,
            name=path.stem,
            label=label,  # pyright: ignore[reportArgumentType]
            environment=env,
            url=f"/api/replay-clips/{quote(rel)}",
        )
    return clips


@router.get("")
def list_clips(_user: CurrentUser, state: State) -> list[ReplayClip]:
    return list(available(state.settings).values())


@router.get("/{clip_path:path}", response_class=FileResponse)
def get_clip(clip_path: str, _user: CurrentUser, state: State) -> FileResponse:
    clips = available(state.settings)
    if clip_path not in clips:  # only listed files: no path traversal
        raise HTTPException(status.HTTP_404_NOT_FOUND, "clip not found")
    path = state.settings.replay_clips_dir / clip_path
    return FileResponse(path, media_type=VIDEO_TYPES[path.suffix.lower()])
