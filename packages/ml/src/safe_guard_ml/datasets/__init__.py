"""Dataset adapters: turn a raw dataset folder into :class:`~safe_guard_ml.index.Clip` records."""

from __future__ import annotations

from pathlib import Path

from safe_guard_ml.config import DatasetConfig
from safe_guard_ml.datasets import caucafall, le2i, replay
from safe_guard_ml.datasets._util import Prober
from safe_guard_ml.index import Clip
from safe_guard_ml.video import probe_video

_ADAPTERS = {
    "caucafall": caucafall.scan,
    "le2i": le2i.scan,
    "replay": replay.scan,
}


def scan_dataset(cfg: DatasetConfig, data_dir: Path, probe: Prober = probe_video) -> list[Clip]:
    """Scan one dataset and return its clips (without split assignment)."""
    root = data_dir / cfg.root
    if not root.is_dir():
        raise FileNotFoundError(f"{cfg.name}: dataset folder not found: {root}")
    return _ADAPTERS[cfg.adapter](cfg, data_dir, probe)
