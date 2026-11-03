"""Event-level evaluation (task M2-13).

An alert is **matched** to a fall when it starts inside the fall's tolerance window
``[fall_start - pre_s, fall_start + post_s]``. ``post_s`` is measured from the fall onset
(not its end) so that slow alerts count as misses whatever the label convention
(CAUCAFall's fall interval runs to the end of the clip).

- A fall with a matched alert is **detected**; the delay is ``alert_start - fall_start``.
- An alert not matched to any fall is a **false alert**. Alerts after a matched one within
  the same fall window are duplicates and are not counted as false alerts.
- False alerts per hour use only the duration of clips **without** a fall.

Clips with ``evaluation == "clip"`` are scored per clip: a fall clip is detected when it
raises any alert (no delay is measured), and every alert in an ADL clip is false.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from safe_guard_core.policy import AlertEvent
from safe_guard_ml.index import Clip


@dataclass(frozen=True)
class MatchConfig:
    pre_s: float = 1.0
    post_s: float = 4.0


@dataclass(frozen=True)
class ClipResult:
    clip_id: str
    has_fall: bool
    detected: bool
    delay_s: float | None
    false_alerts: int
    duration_s: float


def evaluate_clip(clip: Clip, alerts: Sequence[AlertEvent], cfg: MatchConfig) -> ClipResult:
    starts = sorted(a.start_s for a in alerts)
    if clip.evaluation == "clip":
        return ClipResult(
            clip_id=clip.clip_id,
            has_fall=clip.has_fall,
            detected=clip.has_fall and bool(starts),
            delay_s=None,
            false_alerts=0 if clip.has_fall else len(starts),
            duration_s=clip.duration_s,
        )
    matched: set[int] = set()
    delays: list[float] = []
    for fall in clip.falls:
        lo, hi = fall.start_s - cfg.pre_s, fall.start_s + cfg.post_s
        inside = [i for i, s in enumerate(starts) if lo <= s <= hi]
        if inside:
            delays.append(starts[inside[0]] - fall.start_s)
            matched.update(inside)
    false_alerts = len(starts) - len(matched)
    return ClipResult(
        clip_id=clip.clip_id,
        has_fall=clip.has_fall,
        detected=bool(delays) if clip.has_fall else False,
        delay_s=delays[0] if delays else None,
        false_alerts=false_alerts,
        duration_s=clip.duration_s,
    )


@dataclass(frozen=True)
class EventMetrics:
    n_falls: int
    n_detected: int
    n_adl_clips: int
    adl_hours: float
    false_alerts: int  # all clips
    false_alerts_adl: int  # clips without a fall
    recall: float
    precision: float
    f1: float
    false_alerts_per_hour: float
    median_delay_s: float
    adl_clips_with_alert: int
    correct_clips: int  # detected fall clips + ADL clips without any alert
    n_clips: int

    def as_dict(self) -> dict[str, float | int]:
        return dict(self.__dict__)


def summarize(results: Sequence[ClipResult]) -> EventMetrics:
    falls = [r for r in results if r.has_fall]
    adl = [r for r in results if not r.has_fall]
    detected = sum(r.detected for r in falls)
    false_all = sum(r.false_alerts for r in results)
    false_adl = sum(r.false_alerts for r in adl)
    true_alerts = detected
    recall = detected / len(falls) if falls else math.nan
    precision = true_alerts / (true_alerts + false_all) if (true_alerts + false_all) else math.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if not math.isnan(precision) and not math.isnan(recall) and (precision + recall) > 0
        else math.nan
    )
    hours = sum(r.duration_s for r in adl) / 3600.0
    delays = [r.delay_s for r in falls if r.delay_s is not None]
    return EventMetrics(
        n_falls=len(falls),
        n_detected=detected,
        n_adl_clips=len(adl),
        adl_hours=hours,
        false_alerts=false_all,
        false_alerts_adl=false_adl,
        recall=recall,
        precision=precision,
        f1=f1,
        false_alerts_per_hour=false_adl / hours if hours > 0 else math.nan,
        median_delay_s=statistics.median(delays) if delays else math.nan,
        adl_clips_with_alert=sum(r.false_alerts > 0 for r in adl),
        correct_clips=detected + sum(r.false_alerts == 0 for r in adl),
        n_clips=len(results),
    )


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion ``k / n`` (as used in the v2 report)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
