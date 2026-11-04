from __future__ import annotations

import numpy as np
import pytest

from safe_guard_core.policy import PolicyConfig
from safe_guard_ml.calibration import (
    average_precision,
    expected_calibration_error,
    fit_temperature,
    sigmoid,
)
from safe_guard_ml.evaluation import evaluate_set, render_report
from safe_guard_ml.experiment import PolicySearch
from safe_guard_ml.index import Clip
from safe_guard_ml.metrics import MatchConfig
from safe_guard_ml.policy_fit import ClipTrack, fit_policy, policy_grid


def test_temperature_recovers_overconfidence() -> None:
    rng = np.random.default_rng(0)
    true_logit = rng.normal(0, 2, size=20000)
    y = (rng.random(20000) < sigmoid(true_logit)).astype(float)
    t = fit_temperature(true_logit * 3.0, y)  # model 3x overconfident
    assert t == pytest.approx(3.0, rel=0.1)
    ece_before = expected_calibration_error(sigmoid(true_logit * 3.0), y)
    ece_after = expected_calibration_error(sigmoid(true_logit * 3.0 / t), y)
    assert ece_after < ece_before
    assert fit_temperature([0.1, 0.2], [1, 1]) == 1.0  # one class only: unchanged


def test_average_precision() -> None:
    assert average_precision([0.9, 0.8, 0.1, 0.05], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert average_precision([0.9, 0.8, 0.7], [0, 1, 1]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert average_precision([0.9, 0.1], [0, 1], weights=[0, 1]) == pytest.approx(1.0)
    assert np.isnan(average_precision([0.5], [0]))


def _clip(cid: str, fall_at: float | None) -> Clip:
    return Clip.model_validate(
        {"clip_id": cid, "dataset": "d", "video": "v", "group": cid, "fps": 10, "n_frames": 200,
         "width": 1, "height": 1, "fall_label": "descent",
         "falls": [{"start_s": fall_at, "end_s": fall_at + 1}] if fall_at is not None else []}
    )  # fmt: skip


def _scores(fall_at: float | None, bump: float = 0.0) -> ClipTrack:
    t = np.arange(2.0, 20.0, 0.25)
    p = np.full_like(t, 0.05)
    if fall_at is not None:
        p[(t > fall_at) & (t < fall_at + 2.0)] = 0.9
    if bump:
        p[(t > 10) & (t < 10.5)] = bump  # a short spike in an ADL clip
    return ClipTrack(t, p, np.zeros_like(t, dtype=np.bool_))


def test_fit_policy_presets() -> None:
    clips = [_clip("f1", 6.0), _clip("f2", 12.0), _clip("a1", None), _clip("a2", None)]
    scores = {
        "f1": _scores(6.0),
        "f2": _scores(12.0),
        "a1": _scores(None, bump=0.8),
        "a2": _scores(None),
    }
    search = PolicySearch(
        ema_alpha=[1.0], enter=[0.5, 0.7], exit_gap=[0.2], k_of_n=[(1, 1), (3, 4)]
    )
    assert len(policy_grid(search)) == 4
    presets, candidates = fit_policy(clips, scores, search)
    assert len(candidates) == 4
    best = presets["balanced"]
    assert best.metrics.recall == 1.0
    assert best.metrics.false_alerts == 0  # k-of-n filters the short spike
    assert (best.config.k, best.config.n) == (3, 4)
    assert presets["conservative"].metrics.false_alerts == 0

    match = MatchConfig()
    res = evaluate_set("test", clips, scores, best.config, match, window_ap=0.9)
    assert res.events.n_detected == 2
    text = render_report(
        "Run",
        {"run": "x"},
        {"train": {"clips": 4, "windows": 10, "positive": 2, "negative": 7, "ignored": 1}},
        {"temperature": 1.5},
        {k: v.config for k, v in presets.items()},
        {"balanced": [res]},
    )
    assert "| test | 0.900 | 2 | 2 | 100% |" in text
    assert "missed 0" in text


def test_policy_grid_skips_invalid_exit() -> None:
    grid = policy_grid(
        PolicySearch(ema_alpha=[0.5], enter=[0.1, 0.5], exit_gap=[0.2], k_of_n=[(1, 1)])
    )
    assert [g.enter_threshold for g in grid] == [0.5]
    assert isinstance(grid[0], PolicyConfig)


def test_policy_grid_includes_the_spread_gate() -> None:
    grid = policy_grid(
        PolicySearch(
            ema_alpha=[0.5], enter=[0.5], exit_gap=[0.1], k_of_n=[(1, 1)], max_spread=[None, 0.1]
        )
    )
    assert [g.max_spread for g in grid] == [None, 0.1]
