"""Choose alert-policy settings on validation clips (task M2-12).

Every combination in the experiment's policy grid is run through the production
:class:`~safe_guard_core.policy.AlertPolicy` on the calibrated validation scores, and
scored with the event metrics. Three presets are picked:

- ``balanced``: highest event F1;
- ``sensitive``: highest recall with event precision of at least 0.5;
- ``conservative``: highest recall with no false alert on any validation clip.

Ties are broken by fewer false alerts, then shorter median delay.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from safe_guard_core.policy import AlertEvent, PolicyConfig, run_policy
from safe_guard_ml.experiment import PolicySearch
from safe_guard_ml.index import Clip
from safe_guard_ml.metrics import EventMetrics, MatchConfig, evaluate_clip, summarize


class ClipTrack(NamedTuple):
    """One clip's scored windows."""

    times: npt.NDArray[np.float64]  # window end times (s)
    probs: npt.NDArray[np.float64]  # calibrated probabilities
    left_view: npt.NDArray[np.bool_]  # person walked out of the picture
    spread: npt.NDArray[np.float64] | None = None  # ensemble members' disagreement


ClipScores = Mapping[str, ClipTrack]
"""clip id -> scored windows"""


def run_track(config: PolicyConfig, track: ClipTrack) -> list[AlertEvent]:
    spread = None if track.spread is None else track.spread.tolist()
    return run_policy(
        config, track.times.tolist(), track.probs.tolist(), track.left_view.tolist(), spread
    )


PRESETS = ("balanced", "sensitive", "conservative")


@dataclass(frozen=True)
class Candidate:
    config: PolicyConfig
    metrics: EventMetrics


def policy_grid(search: PolicySearch) -> list[PolicyConfig]:
    out: list[PolicyConfig] = []
    for alpha, enter, gap, (k, n), max_spread in product(
        search.ema_alpha, search.enter, search.exit_gap, search.k_of_n, search.max_spread
    ):
        exit_ = round(enter - gap, 4)
        if exit_ <= 0:
            continue
        out.append(
            PolicyConfig(
                ema_alpha=alpha,
                enter_threshold=enter,
                exit_threshold=exit_,
                k=k,
                n=n,
                cooldown_s=search.cooldown_s,
                confirm_s=search.confirm_s,
                max_spread=max_spread,
            )
        )
    return out


def evaluate_policy(
    config: PolicyConfig, clips: Sequence[Clip], scores: ClipScores, match: MatchConfig
) -> EventMetrics:
    results = []
    for clip in clips:
        events = run_track(config, scores[clip.clip_id])
        results.append(evaluate_clip(clip, events, match))
    return summarize(results)


def _key(c: Candidate) -> tuple[float, float]:
    m = c.metrics
    delay = m.median_delay_s if not math.isnan(m.median_delay_s) else 1e9
    return (-m.false_alerts, -delay)


def _nan0(x: float) -> float:
    return 0.0 if math.isnan(x) else x


def pick_presets(candidates: Sequence[Candidate]) -> dict[str, Candidate]:
    def best(pool: Sequence[Candidate], primary: str) -> Candidate:
        return max(pool, key=lambda c: (_nan0(getattr(c.metrics, primary)), *_key(c)))

    out = {"balanced": best(candidates, "f1")}
    precise = [c for c in candidates if _nan0(c.metrics.precision) >= 0.5]
    out["sensitive"] = best(precise or candidates, "recall")
    clean = [c for c in candidates if c.metrics.false_alerts == 0]
    if clean:
        out["conservative"] = best(clean, "recall")
    else:
        out["conservative"] = min(
            candidates, key=lambda c: (c.metrics.false_alerts, -_nan0(c.metrics.recall))
        )
    return out


def fit_policy(
    clips: Sequence[Clip], scores: ClipScores, search: PolicySearch
) -> tuple[dict[str, Candidate], list[Candidate]]:
    match = MatchConfig(pre_s=search.match_pre_s, post_s=search.match_post_s)
    candidates = [
        Candidate(cfg, evaluate_policy(cfg, clips, scores, match)) for cfg in policy_grid(search)
    ]
    return pick_presets(candidates), candidates
