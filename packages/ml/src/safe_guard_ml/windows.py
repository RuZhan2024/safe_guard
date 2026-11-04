"""Labelled training windows built from extracted poses (task M2-04).

Windows are defined by their end time on each clip's scoring grid
(:func:`safe_guard_core.features.window_ends`), exactly as the product scores a stream,
so the model is trained on the same windows it will see in use.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from safe_guard_core.features import (
    FeatureSpec,
    left_view,
    scorable,
    window_ends,
    window_features,
)
from safe_guard_core.poses import PoseSequence
from safe_guard_ml.augment import augment_segment
from safe_guard_ml.experiment import AugmentConfig, LabelRule
from safe_guard_ml.index import Clip, FallInterval


def descent(fall: FallInterval, clip: Clip, rule: LabelRule) -> tuple[float, float]:
    if clip.fall_label == "descent":
        return fall.start_s, fall.end_s
    return fall.start_s, min(fall.end_s, fall.start_s + rule.descent_s)


def window_label(clip: Clip, end_s: float, window_s: float, rule: LabelRule) -> tuple[int, float]:
    """``(label, weight)`` for the window ``[end_s - window_s, end_s]``.

    Fall clips scored per clip have no fall times, so their windows get weight 0.
    """
    if clip.evaluation == "clip" and clip.has_fall:
        return 0, 0.0
    start_s = end_s - window_s
    ignored = False
    for fall in clip.falls:
        a, b = descent(fall, clip, rule)
        overlap = max(0.0, min(end_s, b) - max(start_s, a))
        if overlap >= min(rule.min_overlap_s, b - a) - 1e-9:
            return 1, 1.0
        if a < end_s <= b + rule.ignore_after_s:
            ignored = True
    return 0, (0.0 if ignored else 1.0)


@dataclass(frozen=True)
class Sample:
    clip: int  # index into WindowSet.clips
    end_ms: float
    label: int
    weight: float


class WindowSet:
    """All scoring windows of a set of clips, with labels.

    ``features(i)`` computes the model input of sample ``i``; pass ``rng`` and an
    :class:`AugmentConfig` to get a randomly augmented version for training. Windows
    without enough valid pose frames (:func:`safe_guard_core.features.scorable`) get
    weight 0: the product never scores them, so they are not trained on either.
    """

    def __init__(
        self,
        clips: Sequence[Clip],
        poses_dir: Path,
        spec: FeatureSpec,
        rule: LabelRule,
    ) -> None:
        self.clips = list(clips)
        self.spec = spec
        self.rule = rule
        self.sequences: list[PoseSequence] = []
        missing = [c.clip_id for c in self.clips if not (poses_dir / f"{c.clip_id}.npz").exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} clip(s) have no extracted poses in {poses_dir} "
                f"(first: {missing[0]}); run `sg-ml extract-poses`"
            )
        self.samples: list[Sample] = []
        for ci, clip in enumerate(self.clips):
            seq = PoseSequence.load(poses_dir / f"{clip.clip_id}.npz")
            self.sequences.append(seq)
            for end in window_ends(seq, spec):
                label, weight = window_label(clip, float(end) / 1000.0, spec.window_s, rule)
                self.samples.append(Sample(ci, float(end), label, weight))
        self._cache: npt.NDArray[np.float32] | None = None
        feats = self.all_features()
        self.scorable = np.array([scorable(f, spec) for f in feats], dtype=np.bool_)
        self.left_view = np.array(
            [left_view(self.sequences[s.clip], s.end_ms, spec) for s in self.samples],
            dtype=np.bool_,
        )
        self.samples = [
            s if ok else replace(s, weight=0.0)
            for s, ok in zip(self.samples, self.scorable.tolist(), strict=True)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def extend(self, other: WindowSet) -> None:
        """Append another set's clips and windows (e.g. a second pose view of the same
        clips for training). Both sets must use the same feature spec."""
        if other.spec != self.spec:
            raise ValueError("cannot combine window sets with different feature specs")
        offset = len(self.clips)
        self.clips += other.clips
        self.sequences += other.sequences
        self.samples += [replace(s, clip=s.clip + offset) for s in other.samples]
        self.scorable = np.concatenate([self.scorable, other.scorable])
        self.left_view = np.concatenate([self.left_view, other.left_view])
        self._cache = None

    @property
    def labels(self) -> npt.NDArray[np.float32]:
        return np.array([s.label for s in self.samples], dtype=np.float32)

    @property
    def weights(self) -> npt.NDArray[np.float32]:
        return np.array([s.weight for s in self.samples], dtype=np.float32)

    def aspect(self, ci: int) -> float:
        c = self.clips[ci]
        return c.width / c.height

    def features(
        self,
        i: int,
        rng: np.random.Generator | None = None,
        augment: AugmentConfig | None = None,
    ) -> npt.NDArray[np.float32]:
        s = self.samples[i]
        seq = self.sequences[s.clip]
        aspect = self.aspect(s.clip)
        if rng is not None and augment is not None:
            seq = augment_segment(seq, s.end_ms, self.spec, aspect, augment, rng)
        return window_features(seq, s.end_ms, self.spec, aspect)

    def all_features(self) -> npt.NDArray[np.float32]:
        """``[N, T, F]`` un-augmented features of every sample (computed once, then cached)."""
        if self._cache is None:
            out = np.zeros((len(self), self.spec.n_frames, self.spec.n_features), dtype=np.float32)
            for i in range(len(self)):
                out[i] = self.features(i)
            self._cache = out
        return self._cache

    def clip_indices(self) -> dict[str, list[int]]:
        """Sample indices per clip id, in time order."""
        out: dict[str, list[int]] = {c.clip_id: [] for c in self.clips}
        for i, s in enumerate(self.samples):
            out[self.clips[s.clip].clip_id].append(i)
        return out

    def limit_dataset(
        self, dataset: str, n_keep: int, *, balanced: bool, rng: np.random.Generator
    ) -> None:
        """Keep at most ``n_keep`` labelled windows of ``dataset`` (others get weight 0)."""
        idx = [
            i
            for i, s in enumerate(self.samples)
            if s.weight > 0 and self.clips[s.clip].dataset == dataset
        ]
        if balanced:
            pos = [i for i in idx if self.samples[i].label == 1]
            neg = [i for i in idx if self.samples[i].label == 0]
            half = n_keep // 2
            keep = set(rng.permutation(pos)[: min(half, len(pos))].tolist())
            keep |= set(rng.permutation(neg)[: n_keep - len(keep)].tolist())
        else:
            keep = set(rng.permutation(idx)[:n_keep].tolist())
        for i in idx:
            if i not in keep:
                self.samples[i] = replace(self.samples[i], weight=0.0)

    def count(self, dataset: str) -> int:
        """Labelled (weight > 0) windows of ``dataset``."""
        return sum(
            1 for s in self.samples if s.weight > 0 and self.clips[s.clip].dataset == dataset
        )

    def summary(self) -> dict[str, float]:
        w = self.weights
        y = self.labels
        return {
            "clips": float(len(self.clips)),
            "windows": float(len(self)),
            "positive": float(((y == 1) & (w > 0)).sum()),
            "negative": float(((y == 0) & (w > 0)).sum()),
            "ignored": float((w == 0).sum()),
            "unscorable": float((~self.scorable).sum()),
        }
