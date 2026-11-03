"""Typed configuration loaded from YAML files under ``configs/``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

FallLabel = Literal["descent", "onset_to_end"]
"""How a dataset marks a fall.

- ``descent``: the interval covers only the fall itself (LE2i, replay clips).
- ``onset_to_end``: the interval starts at the fall and runs to the end of the clip,
  including lying on the floor afterwards (CAUCAFall).
"""

SplitName = Literal["train", "val", "test"]

Evaluation = Literal["event", "clip"]
"""How falls are scored.

- ``event``: an alert must start near the labelled fall onset (fall times required).
- ``clip``: a fall clip counts as detected if it raises any alert, and an ADL clip as a
  false alarm if it raises one (the v2 replay rule; fall times not required).
"""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitFractions(_Strict):
    train: float = 0.6
    val: float = 0.2
    test: float = 0.2

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitFractions:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1, got {total}")
        return self


class GroupSplit(_Strict):
    """Assign whole groups (for example subjects) to splits so no group spans two splits."""

    strategy: Literal["group"]
    seed: int = 42
    fractions: SplitFractions = SplitFractions()


class StratifiedSplit(_Strict):
    """Assign individual clips, keeping the fall/no-fall ratio similar in every split."""

    strategy: Literal["stratified"]
    seed: int = 42
    fractions: SplitFractions = SplitFractions()


class FixedSplit(_Strict):
    """Put every clip in one split (for example an external test set)."""

    strategy: Literal["fixed"]
    split: SplitName = "test"


SplitConfig = Annotated[GroupSplit | StratifiedSplit | FixedSplit, Field(discriminator="strategy")]


class ReplayClipEntry(_Strict):
    path: str
    environment: str
    label: Literal["fall", "adl"]
    view: str | None = None
    fall_start_s: float | None = None
    fall_end_s: float | None = None


class DatasetConfig(_Strict):
    name: str
    adapter: Literal["caucafall", "le2i", "replay"]
    root: str = Field(description="Dataset folder, relative to the data directory")
    fall_label: FallLabel
    enabled: bool = True
    evaluation: Evaluation = "event"
    split: SplitConfig
    description: str = ""
    # LE2i
    scenes: list[str] = Field(default_factory=list[str])
    excluded_scenes: dict[str, str] = Field(default_factory=dict[str, str])
    # replay
    clips: list[ReplayClipEntry] = Field(default_factory=list[ReplayClipEntry])

    @classmethod
    def load(cls, path: Path) -> DatasetConfig:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


def load_dataset_configs(configs_dir: Path) -> list[DatasetConfig]:
    """Load every ``configs/datasets/*.yaml``, sorted by file name."""
    paths = sorted((configs_dir / "datasets").glob("*.yaml"))
    return [DatasetConfig.load(p) for p in paths]
