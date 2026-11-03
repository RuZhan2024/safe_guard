"""Pose extraction quality checks (``sg-ml pose-qa``) and skeleton overlays
(``sg-ml render-skeleton``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from safe_guard_core.poses import PoseSequence
from safe_guard_core.skeleton import CONNECTIONS


@dataclass(frozen=True)
class PoseQA:
    clip_id: str
    frames: int
    detection_rate: float
    mean_visibility: float
    longest_gap_s: float
    flagged: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


@dataclass(frozen=True)
class QAThresholds:
    min_detection_rate: float = 0.8
    min_mean_visibility: float = 0.5
    max_gap_s: float = 1.0


def longest_gap_s(seq: PoseSequence) -> float:
    """Longest run of frames without a detection, in seconds."""
    if len(seq) == 0:
        return 0.0
    missing = seq.presence <= 0
    best = 0.0
    start: int | None = None
    for i, m in enumerate([*missing.tolist(), False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            end_t = seq.t_ms[i] if i < len(seq) else seq.t_ms[-1]
            begin_t = seq.t_ms[start - 1] if start > 0 else seq.t_ms[0]
            best = max(best, float(end_t - begin_t) / 1000.0)
            start = None
    return best


DEFAULT_THRESHOLDS = QAThresholds()


def assess(clip_id: str, seq: PoseSequence, th: QAThresholds = DEFAULT_THRESHOLDS) -> PoseQA:
    detected = seq.presence > 0
    mean_vis = float(seq.visibility[detected].mean()) if detected.any() else 0.0
    gap = longest_gap_s(seq)
    reasons: list[str] = []
    if seq.detection_rate < th.min_detection_rate:
        reasons.append(f"detection rate {seq.detection_rate:.0%} < {th.min_detection_rate:.0%}")
    if mean_vis < th.min_mean_visibility:
        reasons.append(f"mean visibility {mean_vis:.2f} < {th.min_mean_visibility:.2f}")
    if gap > th.max_gap_s:
        reasons.append(f"gap of {gap:.1f}s without a person")
    return PoseQA(
        clip_id=clip_id,
        frames=len(seq),
        detection_rate=round(seq.detection_rate, 4),
        mean_visibility=round(mean_vis, 4),
        longest_gap_s=round(gap, 3),
        flagged=bool(reasons),
        reasons=tuple(reasons),
    )


def render_skeleton(video: Path, seq: PoseSequence, out: Path) -> Path:
    """Write ``out`` (mp4) with the skeleton drawn over the source video, for spot checks."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i < len(seq) and seq.presence[i] > 0:
                pts = seq.landmarks[i, :, :2] * np.array([w, h], dtype=np.float32)
                vis = seq.visibility[i]
                for a, b in CONNECTIONS:
                    if vis[a] > 0.3 and vis[b] > 0.3:
                        pa = (int(pts[a, 0]), int(pts[a, 1]))
                        pb = (int(pts[b, 0]), int(pts[b, 1]))
                        cv2.line(frame, pa, pb, (0, 220, 255), 2, cv2.LINE_AA)
                for j in range(pts.shape[0]):
                    if vis[j] > 0.3:
                        cv2.circle(frame, (int(pts[j, 0]), int(pts[j, 1])), 3, (0, 80, 255), -1)
            label = f"t={i / fps:5.2f}s"
            cv2.putText(frame, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            writer.write(frame)
            i += 1
    finally:
        cap.release()
        writer.release()
    return out
