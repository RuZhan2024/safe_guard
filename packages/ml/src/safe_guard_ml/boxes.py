"""Per-frame person bounding boxes from the dataset annotations.

Used to check pose quality: a detected pose whose hip centre lies outside the annotated
person box is a "ghost" (a skeleton fitted to furniture or another object).

- CAUCAFall: each frame label file is ``class cx cy w h`` (YOLO, normalised).
- LE2i: annotation lines ``frame,label,x1,y1,x2,y2`` in pixels (frame numbers 1-based).
- Replay clips have no boxes.
"""

from __future__ import annotations

import re
from pathlib import Path

from safe_guard_ml.index import Clip

Box = tuple[float, float, float, float]  # x1, y1, x2, y2, normalised to [0, 1]

_FRAME = re.compile(r"(\d+)\.txt$")


def _caucafall(folder: Path) -> dict[int, Box]:
    numbered: dict[int, Box] = {}
    for f in folder.iterdir():
        m = _FRAME.search(f.name)
        if f.name.startswith(".") or f.name == "classes.txt" or not m:
            continue
        tokens = f.read_text(encoding="utf-8", errors="ignore").split()
        if len(tokens) < 5:
            continue
        cx, cy, w, h = (float(t) for t in tokens[1:5])
        if w > 0 and h > 0:
            numbered[int(m.group(1))] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    if not numbered:
        return {}
    base = min(numbered)
    return {n - base: b for n, b in numbered.items()}


def _le2i(annotation: Path, width: int, height: int) -> dict[int, Box]:
    out: dict[int, Box] = {}
    for line in annotation.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue
        try:
            frame = int(parts[0])
            x1, y1, x2, y2 = (float(p) for p in parts[2:6])
        except ValueError:
            continue
        if x2 > x1 and y2 > y1:
            out[frame - 1] = (x1 / width, y1 / height, x2 / width, y2 / height)
    return out


def person_boxes(clip: Clip, data_dir: Path) -> dict[int, Box]:
    """Frame index (0-based, as in the extracted poses) to person box; empty if none."""
    video = data_dir / clip.video
    if clip.dataset == "caucafall":
        return _caucafall(video.parent)
    if clip.dataset == "le2i":
        ann = video.parent.parent / "Annotation_files" / (video.stem + ".txt")
        return _le2i(ann, clip.width, clip.height) if ann.exists() else {}
    return {}
