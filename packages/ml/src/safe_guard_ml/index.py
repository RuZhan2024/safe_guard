"""The clip index: one record per video clip, with fall intervals in seconds."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from safe_guard_ml.config import Evaluation, FallLabel, SplitName

#: Falls may end up to this many seconds past the probed duration (label/frame-count rounding).
DURATION_TOLERANCE_S = 0.5


class FallInterval(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start_s: float = Field(ge=0)
    end_s: float

    @model_validator(mode="after")
    def _ordered(self) -> FallInterval:
        if self.end_s <= self.start_s:
            raise ValueError(f"fall end {self.end_s} must be after start {self.start_s}")
        return self


class Clip(BaseModel):
    """One video clip and its labels.

    ``group`` is the unit kept together by grouped splits (subject for CAUCAFall,
    the clip itself where no better grouping exists).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    clip_id: str
    dataset: str
    video: str = Field(description="Path relative to the data directory, with forward slashes")
    group: str
    subject: str | None = None
    scene: str | None = None
    activity: str | None = None
    fps: float = Field(gt=0)
    n_frames: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fall_label: FallLabel
    evaluation: Evaluation = "event"
    falls: list[FallInterval] = Field(default_factory=list[FallInterval])
    split: SplitName | None = None

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps

    @property
    def has_fall(self) -> bool:
        return len(self.falls) > 0

    @model_validator(mode="after")
    def _falls_inside_clip(self) -> Clip:
        limit = self.n_frames / self.fps + DURATION_TOLERANCE_S
        for f in self.falls:
            if f.end_s > limit:
                raise ValueError(
                    f"{self.clip_id}: fall ends at {f.end_s:.2f}s, clip is {self.duration_s:.2f}s"
                )
        return self


class ClipIndex:
    """An ordered collection of clips with unique ids."""

    def __init__(self, clips: Iterable[Clip]) -> None:
        self._clips: list[Clip] = list(clips)
        counts = Counter(c.clip_id for c in self._clips)
        dupes = sorted(cid for cid, n in counts.items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate clip ids: {dupes[:5]}")

    def __iter__(self) -> Iterator[Clip]:
        return iter(self._clips)

    def __len__(self) -> int:
        return len(self._clips)

    def __getitem__(self, clip_id: str) -> Clip:
        for c in self._clips:
            if c.clip_id == clip_id:
                return c
        raise KeyError(clip_id)

    def datasets(self) -> list[str]:
        return sorted({c.dataset for c in self._clips})

    def filter(self, *, dataset: str | None = None, split: str | None = None) -> ClipIndex:
        return ClipIndex(
            c
            for c in self._clips
            if (dataset is None or c.dataset == dataset) and (split is None or c.split == split)
        )

    def fingerprint(self) -> str:
        """Short content hash of the index, recorded in training runs for provenance."""
        h = hashlib.sha256()
        for line in self._lines():
            h.update(line.encode("utf-8"))
        return h.hexdigest()[:16]

    def _lines(self) -> Iterator[str]:
        for c in self._clips:
            yield json.dumps(c.model_dump(mode="json"), sort_keys=True) + "\n"

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(self._lines())
        tmp.replace(path)

    @classmethod
    def read_jsonl(cls, path: Path) -> ClipIndex:
        with path.open(encoding="utf-8") as fh:
            return cls(Clip.model_validate_json(line) for line in fh if line.strip())
