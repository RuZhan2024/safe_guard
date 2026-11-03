"""CAUCAFall adapter.

Layout: ``<root>/Subject.N/<Activity>/`` with one ``.avi`` per folder and one YOLO-style
label file per frame (``<prefix><number>.txt``: ``class cx cy w h``), plus ``classes.txt``
listing the class names in id order (``nofall``, ``fall``).

Frames labelled ``fall`` start at the fall and continue to the end of the clip while the
person lies on the floor, so intervals use ``fall_label: onset_to_end``.
"""

from __future__ import annotations

import re
from pathlib import Path

from safe_guard_ml.config import DatasetConfig
from safe_guard_ml.datasets._util import Prober, is_hidden, rel_posix, slug, subdirs
from safe_guard_ml.index import Clip, FallInterval

# Label files end in the frame number: "cas100001.txt", "cfs1-00001.txt", ...
_FRAME_LABEL = re.compile(r"(\d+)\.txt$")
_SUBJECT = re.compile(r"^Subject\.(\d+)$")
VIDEO_SUFFIXES = (".avi", ".mp4")


def read_frame_labels(folder: Path) -> dict[int, int]:
    """Map frame offset (0-based, from the lowest frame number) to class id.

    Files whose name does not end in ``<digits>.txt`` (a handful of duplicates such as
    ``sals800096a.txt``) are ignored. Empty files are skipped.
    """
    numbered: dict[int, int] = {}
    for f in folder.iterdir():
        if f.name.startswith(".") or f.name == "classes.txt":
            continue
        m = _FRAME_LABEL.search(f.name)
        if not m:
            continue
        tokens = f.read_text(encoding="utf-8", errors="ignore").split()
        if not tokens:
            continue
        numbered[int(m.group(1))] = int(float(tokens[0]))
    if not numbered:
        return {}
    base = min(numbered)
    return {n - base: c for n, c in numbered.items()}


def read_class_names(folder: Path) -> list[str]:
    path = folder / "classes.txt"
    if not path.exists():
        return ["nofall", "fall"]
    return path.read_text(encoding="utf-8", errors="ignore").split()


def fall_interval_from_labels(
    labels: dict[int, int], fall_id: int, fps: float
) -> FallInterval | None:
    """First to last ``fall`` frame, as seconds; ``None`` if no frame is labelled fall."""
    fall_frames = sorted(k for k, c in labels.items() if c == fall_id)
    if not fall_frames:
        return None
    return FallInterval(start_s=fall_frames[0] / fps, end_s=(fall_frames[-1] + 1) / fps)


def scan(cfg: DatasetConfig, data_dir: Path, probe: Prober) -> list[Clip]:
    root = data_dir / cfg.root
    clips: list[Clip] = []
    for subject_dir in subdirs(root):
        m = _SUBJECT.match(subject_dir.name)
        if not m:
            continue
        subject = f"S{int(m.group(1)):02d}"
        for act_dir in subdirs(subject_dir):
            videos = sorted(
                f
                for f in act_dir.iterdir()
                if f.suffix.lower() in VIDEO_SUFFIXES and not is_hidden(f.name)
            )
            if len(videos) != 1:
                raise ValueError(f"{act_dir}: expected one video, found {len(videos)}")
            info = probe(videos[0])
            names = read_class_names(act_dir)
            fall_id = names.index("fall") if "fall" in names else 1
            labels = read_frame_labels(act_dir)
            if not labels:
                raise ValueError(f"{act_dir}: no per-frame label files found")
            interval = fall_interval_from_labels(labels, fall_id, info.fps)
            if interval is not None:
                # Label files can outnumber video frames by one; clamp to the video length.
                interval = FallInterval(
                    start_s=interval.start_s,
                    end_s=min(interval.end_s, info.n_frames / info.fps),
                )
            activity = slug(act_dir.name)
            clips.append(
                Clip(
                    clip_id=f"{cfg.name}/{subject.lower()}/{activity}",
                    dataset=cfg.name,
                    video=rel_posix(videos[0], data_dir),
                    group=subject,
                    subject=subject,
                    activity=activity,
                    fps=info.fps,
                    n_frames=info.n_frames,
                    width=info.width,
                    height=info.height,
                    fall_label=cfg.fall_label,
                    evaluation=cfg.evaluation,
                    falls=[interval] if interval is not None else [],
                )
            )
    return clips
