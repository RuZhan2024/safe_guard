"""Self-recorded replay clips (external test set).

Clips and their labels are listed in the dataset config. With ``evaluation: clip`` a
fall clip without fall times is indexed with its whole duration as the fall (only
"did it alert at all" is scored). With ``evaluation: event`` a fall clip needs
``fall_start_s`` and ``fall_end_s`` (task M1-06) and is skipped with a warning until both
are filled in, so unannotated falls never count as ADL.
"""

from __future__ import annotations

import logging
from pathlib import Path

from safe_guard_ml.config import DatasetConfig
from safe_guard_ml.datasets._util import Prober, rel_posix, slug
from safe_guard_ml.index import Clip, FallInterval

log = logging.getLogger(__name__)


def scan(cfg: DatasetConfig, data_dir: Path, probe: Prober) -> list[Clip]:
    root = data_dir / cfg.root
    clips: list[Clip] = []
    skipped: list[str] = []
    for entry in cfg.clips:
        video = root / entry.path
        if not video.exists():
            raise FileNotFoundError(f"{cfg.name}: clip not found: {video}")
        falls: list[FallInterval] = []
        info = probe(video)
        if entry.label == "fall":
            if entry.fall_start_s is not None and entry.fall_end_s is not None:
                falls.append(FallInterval(start_s=entry.fall_start_s, end_s=entry.fall_end_s))
            elif cfg.evaluation == "clip":
                falls.append(FallInterval(start_s=0.0, end_s=info.n_frames / info.fps))
            else:
                skipped.append(entry.path)
                continue
        clip_id = f"{cfg.name}/{slug(Path(entry.path).stem)}"
        clips.append(
            Clip(
                clip_id=clip_id,
                dataset=cfg.name,
                video=rel_posix(video, data_dir),
                group=clip_id,
                scene=entry.environment,
                activity=slug(Path(entry.path).stem.rsplit("_", 1)[0]),
                fps=info.fps,
                n_frames=info.n_frames,
                width=info.width,
                height=info.height,
                fall_label=cfg.fall_label,
                evaluation=cfg.evaluation,
                falls=falls,
            )
        )
    if skipped:
        log.warning(
            "%s: %d fall clip(s) have no fall times yet and were skipped: %s",
            cfg.name,
            len(skipped),
            ", ".join(skipped),
        )
    return clips
