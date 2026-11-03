"""LE2i adapter.

Layout: ``<root>/<Scene>/Videos/video (N).avi`` with ground truth in
``<root>/<Scene>/Annotation_files/video (N).txt``. The first two lines of an annotation
file are the 1-based frame numbers where the fall begins and ends; the remaining lines
are per-frame bounding boxes. Files without those two lines, or with ``0``/``0``, have no
fall. Only scenes listed in the config are used (Lecture room and Office have no
annotations).
"""

from __future__ import annotations

import re
from pathlib import Path

from safe_guard_ml.config import DatasetConfig
from safe_guard_ml.datasets._util import Prober, is_hidden, rel_posix, slug
from safe_guard_ml.index import Clip, FallInterval

_VIDEO_NUM = re.compile(r"\((\d+)\)")


def parse_annotation(text: str) -> tuple[int, int] | None:
    """Return 1-based ``(start_frame, end_frame)`` of the fall, or ``None`` for no fall."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2 or "," in lines[0] or "," in lines[1]:
        return None
    try:
        start, end = int(lines[0]), int(lines[1])
    except ValueError:
        return None
    if start <= 0 or end <= start:
        return None
    return start, end


def scan(cfg: DatasetConfig, data_dir: Path, probe: Prober) -> list[Clip]:
    root = data_dir / cfg.root
    clips: list[Clip] = []
    for scene in cfg.scenes:
        scene_dir = root / scene
        video_dir = scene_dir / "Videos"
        ann_dir = scene_dir / "Annotation_files"
        if not video_dir.is_dir() or not ann_dir.is_dir():
            raise FileNotFoundError(
                f"{cfg.name}: scene {scene!r} needs Videos/ and Annotation_files/"
            )
        for video in sorted(
            f for f in video_dir.iterdir() if f.suffix.lower() == ".avi" and not is_hidden(f.name)
        ):
            ann = ann_dir / (video.stem + ".txt")
            if not ann.exists():
                raise FileNotFoundError(f"{cfg.name}: missing annotation {ann}")
            info = probe(video)
            frames = parse_annotation(ann.read_text(encoding="utf-8", errors="ignore"))
            falls: list[FallInterval] = []
            if frames is not None:
                start, end = frames
                end_s = min(end / info.fps, info.n_frames / info.fps)
                falls.append(FallInterval(start_s=(start - 1) / info.fps, end_s=end_s))
            m = _VIDEO_NUM.search(video.stem)
            num = f"{int(m.group(1)):02d}" if m else slug(video.stem)
            scene_slug = slug(scene)
            clip_id = f"{cfg.name}/{scene_slug}/video_{num}"
            clips.append(
                Clip(
                    clip_id=clip_id,
                    dataset=cfg.name,
                    video=rel_posix(video, data_dir),
                    # LE2i has no subject ids; each clip is its own group.
                    group=clip_id,
                    scene=scene_slug,
                    fps=info.fps,
                    n_frames=info.n_frames,
                    width=info.width,
                    height=info.height,
                    fall_label=cfg.fall_label,
                    evaluation=cfg.evaluation,
                    falls=falls,
                )
            )
    return clips
