"""Event-level evaluation (task M2-13).

An alert is **matched** to a fall when it starts inside the fall's tolerance window
``[fall_start - pre_s, fall_start + post_s]``. ``post_s`` is measured from the fall onset
(not its end) so that slow alerts count as misses whatever the label convention
(CAUCAFall's fall interval runs to the end of the clip).

- A fall with a matched alert is **detected**; the delay is ``alert_start - fall_start``.
- An alert not matched to any fall is a **false alert**. Alerts after a matched one within
  the same fall window are duplicates and are not counted as false alerts.
- False alerts per hour use only the duration of clips **without** a fall.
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
    )
