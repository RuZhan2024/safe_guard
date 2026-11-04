"""How a bundle copes with slow pose estimation (reliability item 3).

In the browser, MediaPipe runs at whatever rate the computer manages; on a slow machine
that can be well under the 15-30 frames/s of the training videos. The runtime resamples
every window to the model's rate, so fewer frames mean coarser movement rather than a
different input shape. This check streams the public datasets' clips through the
product's runtime path (bundle + :class:`StreamScorer` + alert policy) after dropping
frames to a lower rate, and reports clip-level results per rate.

Only the public datasets are used, so the result can inform design decisions; the replay
clips stay a test set.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from safe_guard_core.bundle import ModelBundle
from safe_guard_core.poses import PoseSequence
from safe_guard_ml.index import Clip, ClipIndex
from safe_guard_ml.metrics import MatchConfig
from safe_guard_ml.release import Metrics, runtime_evaluate

DEFAULT_RATES = (0.0, 15.0, 10.0, 7.5, 5.0)  # 0 = every recorded frame
DEFAULT_DATASETS = ("caucafall", "le2i")


def subsample(seq: PoseSequence, fps: float) -> PoseSequence:
    """Keep at most one frame per ``1/fps`` seconds (the first in each slot), as a pose
    engine that can only process ``fps`` frames per second would. ``fps <= 0`` or a rate at
    or above the recording's keeps every frame."""
    if fps <= 0 or len(seq) < 2:
        return seq
    slot = np.floor((seq.t_ms - seq.t_ms[0]) * fps / 1000.0).astype(np.int64)
    keep = np.ones(len(seq), dtype=bool)
    keep[1:] = slot[1:] != slot[:-1]
    if keep.all():
        return seq
    return PoseSequence(
        seq.t_ms[keep],
        seq.landmarks[keep],
        seq.visibility[keep],
        seq.presence[keep],
        dict(seq.meta),
    )


@dataclass(frozen=True)
class RateResult:
    fps: float  # 0 = every recorded frame
    metrics: Metrics


def clip_sets(index: ClipIndex, datasets: Iterable[str]) -> dict[str, list[Clip]]:
    """Validation and test clips of the given datasets, one set per dataset and split."""
    sets: dict[str, list[Clip]] = {}
    for ds in datasets:
        for split in ("val", "test"):
            clips = [c for c in index if c.dataset == ds and c.split == split]
            if clips:
                sets[f"{ds} {split}"] = clips
    return sets


def fps_check(
    bundle: ModelBundle,
    clips_by_set: Mapping[str, Sequence[Clip]],
    poses_dir: Path,
    rates: Sequence[float] = DEFAULT_RATES,
    match: MatchConfig | None = None,
    log: Callable[[str], None] = print,
) -> list[RateResult]:
    predict = bundle.predictor()
    out: list[RateResult] = []
    for fps in rates:
        log(f"scoring at {_rate(fps)}")
        metrics, _rows = runtime_evaluate(
            clips_by_set,
            poses_dir,
            predict,
            bundle.spec,
            bundle.policy(),
            match or MatchConfig(),
            transform=lambda seq, fps=fps: subsample(seq, fps),
        )
        out.append(RateResult(fps, metrics))
    return out


def _rate(fps: float) -> str:
    return "every frame" if fps <= 0 else f"{fps:g} frames/s"


def render(results: Sequence[RateResult], title: str) -> str:
    sets = list(results[0].metrics) if results else []
    lines = [
        f"# {title}",
        "",
        "Clip-level results through the runtime path (balanced preset) after dropping frames.",
        "",
        "| Frames/s | Set | Falls caught | ADL clips with alert | Clips correct "
        "| Median delay (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        for s in sets:
            m = r.metrics[s]
            delay = m.get("median_delay_s")
            lines.append(
                f"| {_rate(r.fps)} | {s} | {m.get('n_detected')}/{m.get('n_falls')} | "
                f"{m.get('adl_clips_with_alert')}/{m.get('n_adl_clips')} | "
                f"{m.get('correct_clips')}/{m.get('n_clips')} | "
                f"{'-' if delay is None else f'{float(delay):.2f}'} |"
            )
    return "\n".join(lines) + "\n"
