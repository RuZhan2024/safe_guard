"""Streaming scorer: turns incoming pose frames into scored windows.

:class:`StreamScorer` is fed one frame at a time (the API path) and emits a score every
``stride_s``. :func:`score_sequence` scores a recorded :class:`PoseSequence` in one go
(the evaluation path). Both call the same window code and produce identical results.
The model is any callable ``features[T, F] -> probability`` or ``-> (probability, spread)``
(an ensemble also reports how much its members disagree). Windows without enough valid
pose frames are not passed to the model and score 0. Each score also says whether the
person has walked out of the picture (for the alert policy's confirmation step).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from safe_guard_core.features import (
    FeatureSpec,
    left_view,
    scorable,
    window_ends,
    window_features,
)
from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence

Predictor = Callable[[npt.NDArray[np.float32]], "float | tuple[float, float]"]


@dataclass(frozen=True)
class Score:
    end_ms: float
    p: float
    left_view: bool = False
    spread: float = 0.0


def _score(
    predict: Predictor, feats: npt.NDArray[np.float32], spec: FeatureSpec
) -> tuple[float, float]:
    """``(probability, spread)``; unscorable windows give ``(0, 0)``."""
    if not scorable(feats, spec):
        return 0.0, 0.0
    out = predict(feats)
    if isinstance(out, tuple):
        return float(out[0]), float(out[1])
    return float(out), 0.0


def score_sequence(
    seq: PoseSequence, predict: Predictor, spec: FeatureSpec, aspect: float
) -> list[Score]:
    """Score every window of a recorded sequence (window ends from :func:`window_ends`)."""
    out: list[Score] = []
    for end in window_ends(seq, spec):
        p, spread = _score(predict, window_features(seq, float(end), spec, aspect), spec)
        out.append(Score(float(end), p, left_view(seq, float(end), spec), spread))
    return out


class StreamScorer:
    """Buffers frames for one stream and scores a window every ``stride_s``."""

    def __init__(self, predict: Predictor, spec: FeatureSpec, aspect: float) -> None:
        self.predict = predict
        self.spec = spec
        self.aspect = aspect
        self._keep_ms = (spec.window_s + spec.max_gap_s + 1.0) * 1000.0
        self._t: list[int] = []
        self._lm: list[npt.NDArray[np.float32]] = []
        self._vis: list[npt.NDArray[np.float32]] = []
        self._pres: list[float] = []
        self._next_end: float | None = None

    def push(
        self,
        t_ms: int,
        landmarks: npt.NDArray[np.float32] | None,
        visibility: npt.NDArray[np.float32] | None,
    ) -> list[Score]:
        """Add one frame (``landmarks=None`` when no person was detected) and return the
        scores of any windows that this frame completes. Frames whose timestamp is not
        after the previous frame are ignored."""
        if self._t and t_ms <= self._t[-1]:
            return []
        if landmarks is None or visibility is None:
            self._lm.append(np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32))
            self._vis.append(np.zeros((NUM_LANDMARKS,), dtype=np.float32))
            self._pres.append(0.0)
        else:
            self._lm.append(np.asarray(landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, 3))
            self._vis.append(np.asarray(visibility, dtype=np.float32).reshape(NUM_LANDMARKS))
            self._pres.append(1.0)
        self._t.append(int(t_ms))
        if self._next_end is None:
            self._next_end = self._t[0] + self.spec.window_s * 1000.0

        scores: list[Score] = []
        while self._next_end <= t_ms:
            seq = self._buffer()
            feats = window_features(seq, self._next_end, self.spec, self.aspect)
            p, spread = _score(self.predict, feats, self.spec)
            gone = left_view(seq, self._next_end, self.spec)
            scores.append(Score(self._next_end, p, gone, spread))
            self._next_end += self.spec.stride_s * 1000.0
        self._trim()
        return scores

    def _buffer(self) -> PoseSequence:
        return PoseSequence(
            t_ms=np.asarray(self._t, dtype=np.int64),
            landmarks=np.stack(self._lm),
            visibility=np.stack(self._vis),
            presence=np.asarray(self._pres, dtype=np.float32),
        )

    def _trim(self) -> None:
        if self._next_end is None:
            return
        cutoff = self._next_end - self._keep_ms
        drop = 0
        while drop < len(self._t) - 1 and self._t[drop] < cutoff:
            drop += 1
        if drop:
            del self._t[:drop], self._lm[:drop], self._vis[:drop], self._pres[:drop]
