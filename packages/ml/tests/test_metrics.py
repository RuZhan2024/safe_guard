from __future__ import annotations

import pytest

from safe_guard_core.policy import AlertEvent
from safe_guard_ml.index import Clip
from safe_guard_ml.metrics import MatchConfig, evaluate_clip, summarize


def _clip(cid: str, fall: tuple[float, float] | None, seconds: float = 20.0) -> Clip:
    return Clip.model_validate(
        {"clip_id": cid, "dataset": "d", "video": "v", "group": cid, "fps": 10,
         "n_frames": int(seconds * 10), "width": 1, "height": 1, "fall_label": "descent",
         "falls": [{"start_s": fall[0], "end_s": fall[1]}] if fall else []}
    )  # fmt: skip


def _ev(start: float) -> AlertEvent:
    return AlertEvent(start_s=start, end_s=start + 1, peak=0.9)


CFG = MatchConfig(pre_s=1.0, post_s=4.0)


def test_detection_delay_and_duplicates() -> None:
    r = evaluate_clip(_clip("a", (5.0, 6.0)), [_ev(6.5), _ev(8.0)], CFG)
    assert r.detected
    assert r.delay_s == pytest.approx(1.5)
    assert r.false_alerts == 0  # second alert is inside the same fall window


def test_late_early_and_missed() -> None:
    late = evaluate_clip(_clip("a", (5.0, 15.0)), [_ev(9.5)], CFG)  # onset + 4.5 s
    assert not late.detected
    assert late.false_alerts == 1
    early = evaluate_clip(_clip("b", (5.0, 6.0)), [_ev(4.2)], CFG)  # within pre_s
    assert early.detected
    assert early.delay_s == pytest.approx(-0.8)
    assert not evaluate_clip(_clip("c", (5.0, 6.0)), [], CFG).detected


def test_summary() -> None:
    results = [
        evaluate_clip(_clip("f1", (5, 6)), [_ev(5.5)], CFG),
        evaluate_clip(_clip("f2", (5, 6)), [], CFG),
        evaluate_clip(_clip("adl1", None, seconds=1800), [_ev(100)], CFG),
        evaluate_clip(_clip("adl2", None, seconds=1800), [], CFG),
    ]
    m = summarize(results)
    assert (m.n_falls, m.n_detected, m.n_adl_clips) == (2, 1, 2)
    assert m.recall == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.adl_hours == pytest.approx(1.0)
    assert m.false_alerts_per_hour == pytest.approx(1.0)
    assert m.median_delay_s == pytest.approx(0.5)


def test_clip_level_scoring_and_wilson() -> None:
    from safe_guard_ml.metrics import wilson_interval

    fall = _clip("f", (0.0, 20.0)).model_copy(update={"evaluation": "clip"})
    adl = _clip("a", None).model_copy(update={"evaluation": "clip"})
    r_fall = evaluate_clip(fall, [_ev(15.0)], CFG)  # far from "onset" 0: still detected
    r_adl = evaluate_clip(adl, [_ev(3.0), _ev(9.0)], CFG)
    assert r_fall.detected
    assert r_fall.delay_s is None
    assert r_adl.false_alerts == 2
    m = summarize([r_fall, r_adl, evaluate_clip(adl, [], CFG)])
    assert (m.correct_clips, m.n_clips, m.adl_clips_with_alert) == (2, 3, 1)
    lo, hi = wilson_interval(23, 24)
    assert lo == pytest.approx(0.798, abs=0.001)  # the v2 report's interval for 23/24
    assert hi == pytest.approx(0.993, abs=0.001)
