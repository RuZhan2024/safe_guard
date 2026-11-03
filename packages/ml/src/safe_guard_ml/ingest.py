"""Build the clip index from the dataset configs (``sg-ml ingest``)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from safe_guard_ml.config import DatasetConfig, load_dataset_configs
from safe_guard_ml.datasets import Prober, scan_dataset
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.splits import (
    SplitAssignment,
    apply_assignment,
    check_no_leakage,
    make_assignment,
)
from safe_guard_ml.video import probe_video

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Paths:
    data_dir: Path
    configs_dir: Path

    @property
    def index_file(self) -> Path:
        return self.data_dir / "index" / "clips.jsonl"

    def split_file(self, dataset: str) -> Path:
        return self.configs_dir / "splits" / f"{dataset}.yaml"


def _splits_for(
    cfg: DatasetConfig, clips: list[Clip], paths: Paths, *, regenerate: bool
) -> list[Clip]:
    path = paths.split_file(cfg.name)
    # Fixed splits are deterministic, so they are always rebuilt (new replay clips appear
    # once their fall times are annotated).
    if path.exists() and not regenerate and cfg.split.strategy != "fixed":
        assignment = SplitAssignment.load(path)
    else:
        assignment = make_assignment(cfg, clips)
        assignment.save(path)
        log.info("wrote %s", path)
    return apply_assignment(assignment, clips)


def build_index(
    paths: Paths,
    *,
    datasets: list[str] | None = None,
    regenerate_splits: bool = False,
    probe: Prober = probe_video,
) -> ClipIndex:
    clips: list[Clip] = []
    for cfg in load_dataset_configs(paths.configs_dir):
        if not cfg.enabled or (datasets and cfg.name not in datasets):
            continue
        found = scan_dataset(cfg, paths.data_dir, probe)
        log.info(
            "%s: %d clips (%d with a fall)", cfg.name, len(found), sum(c.has_fall for c in found)
        )
        clips.extend(_splits_for(cfg, found, paths, regenerate=regenerate_splits))
    check_no_leakage(clips)
    index = ClipIndex(clips)
    index.write_jsonl(paths.index_file)
    return index
