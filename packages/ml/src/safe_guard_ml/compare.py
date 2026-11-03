"""Compare pose-estimation settings on chosen clips (``sg-ml compare-poses``, task M1-10).

Each variant is a pose model plus landmarker thresholds. For every fall clip the report
gives the share of frames with a detected person in three phases around the labelled
fall onset: before (1 s), descent (1.5 s) and on the floor (the next 3.5 s), plus the
processing time per frame, which bounds what the browser can sustain.
"""

from __future__ import annotations

import math
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from safe_guard_core.poses import PoseSequence
from safe_guard_ml.index import Clip
from safe_guard_ml.pose import LandmarkerOptions, sha256_file

_BASE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
MODEL_URLS = {
    "lite": f"{_BASE_URL}/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": f"{_BASE_URL}/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "heavy": f"{_BASE_URL}/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}


@dataclass(frozen=True)
class Variant:
    name: str
    model: str  # key of MODEL_URLS
    threshold: float  # detection, presence and tracking confidence

    @property
    def options(self) -> LandmarkerOptions:
        return LandmarkerOptions(
            num_poses=1,
            min_pose_detection_confidence=self.threshold,
            min_pose_presence_confidence=self.threshold,
            min_tracking_confidence=self.threshold,
        )


DEFAULT_VARIANTS: tuple[Variant, ...] = (
    Variant("full-0.50", "full", 0.50),  # current setting (configs/pose.yaml)
    Variant("full-0.30", "full", 0.30),
    Variant("full-0.15", "full", 0.15),
    Variant("heavy-0.50", "heavy", 0.50),
    Variant("heavy-0.30", "heavy", 0.30),
)

PHASES: dict[str, tuple[float, float]] = {
    "before": (-1.0, 0.0),
    "descent": (0.0, 1.5),
    "floor": (1.5, 5.0),
}


def download_model(model: str, dest_dir: Path) -> tuple[Path, str]:
    dest = dest_dir / f"pose_landmarker_{model}-v1.task"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(MODEL_URLS[model], timeout=60) as resp, tmp.open("wb") as out:
            while block := resp.read(1 << 20):
                out.write(block)
        tmp.replace(dest)
    return dest, sha256_file(dest)


def phase_detection(seq: PoseSequence, onset_s: float) -> dict[str, float]:
    """Share of frames with a detection in each phase around ``onset_s`` (NaN if no frames)."""
    t = seq.t_ms.astype(np.float64) / 1000.0
    detected = seq.presence > 0
    out: dict[str, float] = {}
    for name, (a, b) in PHASES.items():
        mask = (t >= onset_s + a) & (t < onset_s + b)
        out[name] = float(detected[mask].mean()) if mask.any() else math.nan
    out["all"] = float(detected.mean()) if len(seq) else math.nan
    return out


def select_clips(
    clips: Sequence[Clip], baseline_dir: Path, *, threshold: float = 0.7, controls: int = 4
) -> tuple[list[Clip], list[Clip]]:
    """Return ``(weak, controls)``: fall clips whose baseline detection around the onset is
    below ``threshold``, and ``controls`` well-detected fall clips (one per dataset in
    turn) to catch regressions."""
    weak: list[Clip] = []
    good: list[Clip] = []
    for clip in clips:
        if not clip.has_fall:
            continue
        path = baseline_dir / f"{clip.clip_id}.npz"
        if not path.exists():
            continue
        det = phase_detection(PoseSequence.load(path), clip.falls[0].start_s)
        around = np.nanmean([det["before"], det["descent"], det["floor"]])
        (weak if around < threshold else good).append(clip)
    picked: list[Clip] = []
    by_ds: dict[str, list[Clip]] = {}
    for c in good:
        by_ds.setdefault(c.dataset, []).append(c)
    while len(picked) < controls and any(by_ds.values()):
        for ds in sorted(by_ds):
            if by_ds[ds] and len(picked) < controls:
                picked.append(by_ds[ds].pop(0))
    return weak, picked


def report(
    clips: Sequence[Clip],
    variants: Sequence[Variant],
    poses_root: Path,
    seconds_per_frame: dict[str, float],
    control_ids: set[str],
) -> str:
    def pct(x: float) -> str:
        return "-" if math.isnan(x) else f"{x:.0%}"

    lines = ["# Pose settings comparison", ""]
    lines += [
        "Share of frames with a detected person around each fall onset: "
        "before (1 s), descent (1.5 s), on the floor (next 3.5 s). "
        "Rows marked * are well-detected control clips.",
        "",
        "## Summary (weak clips only)",
        "",
        "| Variant | before | descent | floor | ms/frame |",
        "| --- | --- | --- | --- | --- |",
    ]
    table: dict[str, dict[str, dict[str, float]]] = {}
    for v in variants:
        table[v.name] = {}
        for c in clips:
            path = poses_root / v.name / f"{c.clip_id}.npz"
            if path.exists():
                table[v.name][c.clip_id] = phase_detection(
                    PoseSequence.load(path), c.falls[0].start_s
                )
    for v in variants:
        rows = [d for cid, d in table[v.name].items() if cid not in control_ids]
        means = {k: float(np.nanmean([r[k] for r in rows])) if rows else math.nan for k in PHASES}
        ms = seconds_per_frame.get(v.name, math.nan) * 1000
        lines.append(
            f"| {v.name} | {pct(means['before'])} | {pct(means['descent'])} | "
            f"{pct(means['floor'])} | {'-' if math.isnan(ms) else f'{ms:.1f}'} |"
        )
    lines += ["", "## Per clip (descent / floor)", ""]
    lines.append("| Clip | " + " | ".join(v.name for v in variants) + " |")
    lines.append("| --- |" + " --- |" * len(variants))
    for c in clips:
        cells = []
        for v in variants:
            d = table[v.name].get(c.clip_id)
            cells.append("-" if d is None else f"{pct(d['descent'])} / {pct(d['floor'])}")
        mark = " *" if c.clip_id in control_ids else ""
        lines.append(f"| {c.clip_id}{mark} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def time_per_frame(
    model_path: Path, options: LandmarkerOptions, video: Path, frames: int = 150
) -> float:
    """Average seconds per frame for one video in a single process (no parallel load)."""
    import time

    from safe_guard_ml.extract import MediaPipeLandmarker, iter_frames

    with MediaPipeLandmarker(model_path, options) as lm:
        n = 0
        started = time.perf_counter()
        for t_ms, rgb in iter_frames(video):
            lm.detect(rgb, t_ms)
            n += 1
            if n >= frames:
                break
        elapsed = time.perf_counter() - started
    return elapsed / max(n, 1)
