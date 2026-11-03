"""Per-alert diagnostics and saved scores, to explain false alerts and misses."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from safe_guard_core.policy import PolicyConfig, run_policy
from safe_guard_ml.policy_fit import ClipScores
from safe_guard_ml.windows import WindowSet


def alert_rows(
    set_name: str, windows: WindowSet, scores: ClipScores, policy: PolicyConfig
) -> list[dict[str, Any]]:
    """One row per alert: when it started, how high the score went, and how much of the
    window that triggered it had a valid pose."""
    feats = windows.all_features()
    per_clip = windows.clip_indices()
    rows: list[dict[str, Any]] = []
    for ci, clip in enumerate(windows.clips):
        times, probs = scores[clip.clip_id]
        idx = per_clip[clip.clip_id]
        for ev in run_policy(policy, times.tolist(), probs.tolist()):
            j = int(np.argmin(np.abs(times - ev.start_s)))
            rows.append(
                {
                    "set": set_name,
                    "clip_id": clip.clip_id,
                    "has_fall": clip.has_fall,
                    "start_s": round(ev.start_s, 2),
                    "end_s": round(ev.end_s, 2),
                    "peak": round(ev.peak, 4),
                    "window_valid": round(float(feats[idx[j], :, -1].mean()), 3),
                    "clip_pose_detection": round(windows.sequences[ci].detection_rate, 3),
                }
            )
    return rows


def save_scores(path: Path, scores: ClipScores) -> None:
    """Save window end times and calibrated probabilities per clip (``<clip>|t``, ``<clip>|p``)."""
    arrays: dict[str, np.ndarray] = {}
    for clip_id, (t, p) in scores.items():
        key = clip_id.replace("/", "~")
        arrays[f"{key}|t"] = t
        arrays[f"{key}|p"] = p
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def render_false_alerts(rows: list[Mapping[str, Any]]) -> str:
    adl = [r for r in rows if not r["has_fall"]]
    lines = ["", "## False alerts in ADL clips (balanced preset)", ""]
    if not adl:
        return "\n".join([*lines, "None.", ""])
    lines += [
        "| Set | Clip | Start (s) | Peak p | Valid pose in window | Pose detection in clip |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in adl:
        lines.append(
            f"| {r['set']} | {r['clip_id']} | {r['start_s']:.2f} | {r['peak']:.2f} | "
            f"{r['window_valid']:.0%} | {r['clip_pose_detection']:.0%} |"
        )
    return "\n".join(lines) + "\n"
