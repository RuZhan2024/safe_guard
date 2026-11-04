"""One monitoring session's scoring: frames in, window scores, alert states and events out.

``SessionPipeline`` is pure computation (no I/O): the WebSocket handler feeds it frames
and stores what it reports. It wraps the same ``StreamScorer`` and ``AlertPolicy`` that the
training pipeline evaluated, so the product behaves as the model card says.
"""

from __future__ import annotations

import json
import zlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import AlertPolicy, PolicyConfig, PolicyOutput
from safe_guard_core.poses import NUM_LANDMARKS
from safe_guard_core.runtime import Predictor, StreamScorer

__all__ = ["Predictor", "SessionPipeline"]


@dataclass(frozen=True)
class Frame:
    t_ms: int
    landmarks: npt.NDArray[np.float32] | None  # [33, 3] normalised image coordinates
    visibility: npt.NDArray[np.float32] | None  # [33]


@dataclass(frozen=True)
class Status:
    t_ms: float  # end of the scored window (client clock)
    p: float
    smoothed: float
    state: str
    spread: float = 0.0  # disagreement of an ensemble's members (0 for a single model)


@dataclass(frozen=True)
class EventStarted:
    key: int
    stream_t_s: float
    smoothed: float


@dataclass(frozen=True)
class EventEnded:
    key: int
    stream_t_s: float
    peak: float


@dataclass(frozen=True)
class ClipReady:
    key: int
    frames: list[Frame]
    complete: bool


@dataclass
class Output:
    statuses: list[Status] = field(default_factory=list[Status])
    started: list[EventStarted] = field(default_factory=list[EventStarted])
    ended: list[EventEnded] = field(default_factory=list[EventEnded])
    clips: list[ClipReady] = field(default_factory=list[ClipReady])

    def extend(self, other: Output) -> None:
        self.statuses += other.statuses
        self.started += other.started
        self.ended += other.ended
        self.clips += other.clips


@dataclass
class _Recording:
    key: int
    until_ms: float
    frames: list[Frame]


class SessionPipeline:
    def __init__(
        self,
        predict: Predictor,
        spec: FeatureSpec,
        policy: PolicyConfig,
        aspect: float,
        *,
        pre_s: float = 5.0,
        post_s: float = 10.0,
    ) -> None:
        self.scorer = StreamScorer(predict, spec, aspect)
        self.policy = AlertPolicy(policy)
        self.pre_ms = pre_s * 1000.0
        self.post_ms = post_s * 1000.0
        # Raw frames kept for the skeleton clip of the next event: the event starts at a
        # window end (up to one window plus the confirmation after the fall), so keep
        # enough history for pre_s before that.
        self._keep_ms = self.pre_ms + (spec.window_s + policy.confirm_s + 1.0) * 1000.0
        self._history: deque[Frame] = deque()
        self._recordings: list[_Recording] = []
        self._next_key = 1
        self._open: tuple[int, float] | None = None  # (key, peak) of the active event
        self.frames_seen = 0
        self.windows_scored = 0
        self.last_status: Status | None = None

    def push(self, frame: Frame) -> Output:
        out = Output()
        if self._history and frame.t_ms <= self._history[-1].t_ms:
            return out  # out of order or duplicate
        self.frames_seen += 1
        self._history.append(frame)
        while self._history and frame.t_ms - self._history[0].t_ms > self._keep_ms:
            self._history.popleft()
        for rec in self._recordings:
            rec.frames.append(frame)
        for score in self.scorer.push(frame.t_ms, frame.landmarks, frame.visibility):
            self.windows_scored += 1
            res = self.policy.update(score.end_ms / 1000.0, score.p, score.left_view, score.spread)
            out.extend(self._handle(res))
        out.clips += self._finished_recordings(frame.t_ms)
        return out

    def close(self) -> Output:
        """End of the stream: raise a pending alert, close an open event, flush clips."""
        out = Output()
        n = len(self.policy.events)
        for ev in self.policy.finish()[n:]:
            if self._open is None:  # an alert that was waiting for confirmation
                self._open = (self._start_event(ev.start_s * 1000.0, ev.peak, out), ev.peak)
            key, peak = self._open
            out.ended.append(EventEnded(key, ev.end_s, max(peak, ev.peak)))
            self._open = None
        out.clips += [ClipReady(r.key, r.frames, complete=False) for r in self._recordings]
        self._recordings = []
        return out

    def _start_event(self, t_ms: float, smoothed: float, out: Output) -> int:
        key = self._next_key
        self._next_key += 1
        pre = [f for f in self._history if f.t_ms >= t_ms - self.pre_ms]
        self._recordings.append(_Recording(key, t_ms + self.post_ms, pre))
        out.started.append(EventStarted(key, t_ms / 1000.0, smoothed))
        return key

    def _handle(self, res: PolicyOutput) -> Output:
        out = Output()
        status = Status(res.t_s * 1000.0, res.p, res.smoothed, res.state, res.spread)
        self.last_status = status
        out.statuses.append(status)
        if res.event_started:
            key = self._start_event(res.t_s * 1000.0, res.smoothed, out)
            self._open = (key, res.smoothed)
        elif self._open is not None:
            self._open = (self._open[0], max(self._open[1], res.smoothed))
        if res.event_ended and self._open is not None:
            out.ended.append(EventEnded(self._open[0], res.t_s, self._open[1]))
            self._open = None
        return out

    def _finished_recordings(self, now_ms: float) -> list[ClipReady]:
        done = [r for r in self._recordings if now_ms >= r.until_ms]
        self._recordings = [r for r in self._recordings if now_ms < r.until_ms]
        return [ClipReady(r.key, r.frames, complete=True) for r in done]


def encode_clip(frames: list[Frame]) -> bytes:
    """Skeleton frames as zlib-compressed JSON (rounded to keep events small)."""
    rows: list[dict[str, object]] = []
    for f in frames:
        lm = None if f.landmarks is None else np.round(f.landmarks, 4).tolist()
        vis = None if f.visibility is None else np.round(f.visibility, 3).tolist()
        rows.append({"t_ms": f.t_ms, "landmarks": lm, "visibility": vis})
    return zlib.compress(json.dumps(rows, separators=(",", ":")).encode(), level=6)


def decode_clip(data: bytes) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = json.loads(zlib.decompress(data))
    return rows


def parse_frame(raw: object) -> Frame:
    """Validate one client frame ``{t_ms, landmarks: [[x, y, z]] * 33 | null, visibility}``."""
    if not isinstance(raw, dict):
        raise ValueError("frame must be an object")
    d: dict[str, object] = raw  # pyright: ignore[reportUnknownVariableType]
    t = d.get("t_ms")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not np.isfinite(t):
        raise ValueError("t_ms must be a number")
    lm_raw = d.get("landmarks")
    vis_raw = d.get("visibility")
    if lm_raw is None:
        return Frame(int(t), None, None)
    try:
        lm = np.asarray(lm_raw, dtype=np.float32)
        vis = (
            np.ones((NUM_LANDMARKS,), dtype=np.float32)
            if vis_raw is None
            else np.asarray(vis_raw, dtype=np.float32)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("landmarks and visibility must be numbers") from exc
    if lm.shape != (NUM_LANDMARKS, 3) or vis.shape != (NUM_LANDMARKS,):
        raise ValueError(
            f"expected {NUM_LANDMARKS} landmarks of [x, y, z] and {NUM_LANDMARKS} visibilities"
        )
    if not (np.isfinite(lm).all() and np.isfinite(vis).all()):
        raise ValueError("landmarks must be finite")
    return Frame(int(t), lm, vis)
