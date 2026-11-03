"""Test evaluation and the run report (task M2-14)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from safe_guard_core.policy import PolicyConfig, run_policy
from safe_guard_ml.index import Clip
from safe_guard_ml.metrics import (
    ClipResult,
    EventMetrics,
    MatchConfig,
    evaluate_clip,
    summarize,
    wilson_interval,
)
from safe_guard_ml.policy_fit import ClipScores


@dataclass(frozen=True)
class SetResult:
    name: str
    window_ap: float
    events: EventMetrics
    clips: list[ClipResult]


def evaluate_set(
    name: str,
    clips: Sequence[Clip],
    scores: ClipScores,
    policy: PolicyConfig,
    match: MatchConfig,
    window_ap: float,
) -> SetResult:
    results = []
    for clip in clips:
        times, probs = scores[clip.clip_id]
        results.append(
            evaluate_clip(clip, run_policy(policy, times.tolist(), probs.tolist()), match)
        )
    return SetResult(name, window_ap, summarize(results), results)


def _pct(x: float) -> str:
    return "-" if math.isnan(x) else f"{x:.0%}"


def _num(x: float, fmt: str = ".2f") -> str:
    return "-" if math.isnan(x) else format(x, fmt)


def _ci(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} ({k / n:.0%}; {lo:.0%}-{hi:.0%})"


def render_report(
    title: str,
    meta: Mapping[str, object],
    data_summary: Mapping[str, Mapping[str, float]],
    calibration: Mapping[str, float],
    presets: Mapping[str, PolicyConfig],
    results: Mapping[str, Sequence[SetResult]],
    primary: str = "balanced",
) -> str:
    lines = [f"# {title}", ""]
    lines += [f"- {k}: `{v}`" for k, v in meta.items()]
    lines += ["", "## Data (windows)", ""]
    lines += [
        "| Set | Clips | Windows | Positive | Negative | Ignored | of which unscorable |",
        "|" + " --- |" * 7,
    ]
    for name, s in data_summary.items():
        lines.append(
            f"| {name} | {s['clips']:.0f} | {s['windows']:.0f} | {s['positive']:.0f} | "
            f"{s['negative']:.0f} | {s['ignored']:.0f} | {s.get('unscorable', 0):.0f} |"
        )
    lines += ["", "## Calibration (validation)", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in calibration.items()]
    lines += ["", "## Alert presets (fitted on validation)", "",
              "| Preset | EMA alpha | Enter | Exit | k of n | Cooldown (s) |",
              "| --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for name, p in presets.items():
        lines.append(
            f"| {name} | {p.ema_alpha} | {p.enter_threshold} | {p.exit_threshold} | "
            f"{p.k} of {p.n} | {p.cooldown_s:g} |"
        )
    for preset, sets in results.items():
        mark = " (primary)" if preset == primary else ""
        lines += ["", f"## Results: {preset} preset{mark}", "",
                  "| Set | Window AP | Falls | Detected | Recall | Precision | F1 | "
                  "False alerts (all clips) | False alerts (ADL clips) | ADL minutes | "
                  "False alerts / ADL hour | Median delay (s) |",
                  "|" + " --- |" * 12]  # fmt: skip
        for r in sets:
            e = r.events
            lines.append(
                f"| {r.name} | {_num(r.window_ap, '.3f')} | {e.n_falls} | {e.n_detected} | "
                f"{_pct(e.recall)} | {_pct(e.precision)} | {_pct(e.f1)} | {e.false_alerts} | "
                f"{e.false_alerts_adl} | {e.adl_hours * 60:.1f} | "
                f"{_num(e.false_alerts_per_hour, '.1f')} | {_num(e.median_delay_s)} |"
            )
        lines += ["", "Clip-level decisions (count, rate and 95% Wilson interval):", "",
                  "| Set | Correct clips | Fall clips detected | ADL clips without alert |",
                  "| --- | --- | --- | --- |"]  # fmt: skip
        for r in sets:
            e = r.events
            n_adl_ok = e.n_adl_clips - e.adl_clips_with_alert
            lines.append(
                f"| {r.name} | {_ci(e.correct_clips, e.n_clips)} | "
                f"{_ci(e.n_detected, e.n_falls)} | {_ci(n_adl_ok, e.n_adl_clips)} |"
            )
    if primary in results:
        lines += ["", f"## Missed falls and false alerts ({primary} preset)", ""]
        for r in results[primary]:
            missed = [c.clip_id for c in r.clips if c.has_fall and not c.detected]
            noisy = [f"{c.clip_id} ({c.false_alerts})" for c in r.clips if c.false_alerts]
            lines.append(f"- **{r.name}**: missed {len(missed)}: {', '.join(missed) or '-'}")
            lines.append(f"  false alerts in: {', '.join(noisy) or '-'}")
    return "\n".join(lines) + "\n"
