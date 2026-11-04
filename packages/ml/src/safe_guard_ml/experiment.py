"""Experiment configuration (``configs/experiments/*.yaml``) and run folders."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from safe_guard_core.features import FeatureSpec


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceLimit(_Cfg):
    """Cap a secondary dataset's training windows (the v2 "mix25 balanced" protocol).

    The dataset keeps ``fraction`` x (labelled training windows of ``relative_to``)
    windows, drawn at random with the given seed; ``balanced`` takes half falls, half not.
    """

    relative_to: str
    fraction: float = Field(gt=0)
    balanced: bool = True


class DataSelection(_Cfg):
    train: list[str] = Field(description="Datasets whose train split is used for training")
    val: list[str] = Field(description="Datasets whose val split is used for model selection")
    test: list[str] = Field(description="Datasets whose test split is evaluated (one row each)")
    limits: dict[str, SourceLimit] = Field(default_factory=dict[str, SourceLimit])
    train_views: list[Literal["full", "crop"]] = Field(
        default_factory=lambda: ["full"],
        description="Pose views for training; full-frame poses are always used. 'crop' adds "
        "poses from the datasets' person-box crops (sg-ml extract-poses --crop). Validation "
        "and test always use full-frame poses, as the product does.",
    )


class LabelRule(_Cfg):
    """How a window gets its label (data-notes.md finding 1).

    The *descent* of a fall is ``[start, end]`` for datasets labelled ``descent`` and
    ``[onset, onset + descent_s]`` for ``onset_to_end`` datasets. A window is positive when
    it overlaps the descent by at least ``min_overlap_s`` (or the whole descent if shorter).
    Windows that end during the descent with less overlap, or up to ``ignore_after_s``
    after it, are ignored (weight 0): they show the person falling or lying, which should
    neither be rewarded nor punished.
    """

    descent_s: float = Field(default=1.5, gt=0)
    min_overlap_s: float = Field(default=0.3, gt=0)
    ignore_after_s: float = Field(default=2.0, ge=0)


class AugmentConfig(_Cfg):
    mirror_p: float = Field(default=0.5, ge=0, le=1)
    rotate_deg: float = Field(default=10.0, ge=0)
    jitter: float = Field(default=0.004, ge=0, description="Std of landmark noise (image units)")
    frame_drop_p: float = Field(default=0.05, ge=0, le=1)
    time_warp: float = Field(default=0.15, ge=0, lt=0.5, description="Max relative speed change")


class ModelConfig(_Cfg):
    kind: Literal["tcn"] = "tcn"
    channels: int = Field(default=64, ge=8)
    levels: int = Field(default=4, ge=1)
    kernel: int = Field(default=3, ge=2)
    dropout: float = Field(default=0.2, ge=0, lt=1)


class TrainConfig(_Cfg):
    epochs: int = Field(default=40, ge=1)
    batch_size: int = Field(default=128, ge=1)
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-2, ge=0)
    patience: int = Field(default=8, ge=1)
    grad_clip: float | None = Field(default=1.0, gt=0, description="Max gradient norm")
    device: Literal["auto", "cpu", "cuda"] = "auto"


class PolicySearch(_Cfg):
    match_pre_s: float = 1.0
    match_post_s: float = 4.0
    cooldown_s: float = 30.0
    confirm_s: float = Field(
        default=1.5,
        ge=0,
        description="Delay before alerting; the alert is dropped if the person walks out of view",
    )
    ema_alpha: list[float] = Field(default_factory=lambda: [0.3, 0.5, 0.7, 1.0])
    enter: list[float] = Field(
        default_factory=lambda: [round(0.3 + 0.05 * i, 2) for i in range(13)]
    )
    exit_gap: list[float] = Field(default_factory=lambda: [0.1, 0.2])
    k_of_n: list[tuple[int, int]] = Field(default_factory=lambda: [(1, 1), (2, 3), (3, 4)])
    max_spread: list[float | None] = Field(
        default_factory=lambda: [None],
        description="Ensemble disagreement limits to try (None = no limit); ensembles only",
    )


class ExperimentConfig(_Cfg):
    name: str
    seed: int = 42
    description: str = ""
    data: DataSelection
    features: FeatureSpec = FeatureSpec()
    labels: LabelRule = LabelRule()
    augment: AugmentConfig = AugmentConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    policy: PolicySearch = PolicySearch()

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def git_revision(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    rev = out.stdout.strip() or "unknown"
    return rev + ("-dirty" if dirty.stdout.strip() else "")


def new_run_dir(runs_dir: Path, name: str) -> Path:
    """``<runs_dir>/<UTC timestamp>-<name>``; waits a second if that name is taken."""
    while True:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        path = runs_dir / f"{stamp}-{name}"
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            time.sleep(1.0)


def write_run_meta(run_dir: Path, cfg: ExperimentConfig, extra: dict[str, Any]) -> None:
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **extra,
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
