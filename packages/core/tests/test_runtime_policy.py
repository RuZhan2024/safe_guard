from __future__ import annotations

import numpy as np
import pytest

from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import AlertPolicy, PolicyConfig, run_policy
from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_core.runtime import StreamScorer, score_sequence

SPEC = FeatureSpec(rate_hz=12.5, window_s=1.2, stride_s=0.3, max_gap_s=0.4, hold_s=0.1)


def _random_sequence(seed: int) -> PoseSequence:
    rng = np.random.default_rng(seed)
    dt = rng.integers(25, 90, size=200)  # irregular camera timing
    t = np.cumsum(dt).astype(np.int64)
    pres = (rng.random(200) > 0.2).astype(np.float32)
    lms = rng.uniform(0.05, 0.95, (200, NUM_LANDMARKS, 3)).astype(np.float32)
    lms[pres == 0] = np.nan
    vis = rng.uniform(0.6, 1.0, (200, NUM_LANDMARKS)).astype(np.float32)
    return PoseSequence(t, lms, vis, pres)


def _predict(x: np.ndarray) -> float:
    return float(np.tanh(np.abs(x).mean() + x[:, 0].sum() * 0.01) * 0.5 + 0.5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_streaming_matches_offline_scoring(seed: int) -> None:
    seq = _random_sequence(seed)
    offline = score_sequence(seq, _predict, SPEC, aspect=4 / 3)
    scorer = StreamScorer(_predict, SPEC, aspect=4 / 3)
    online = []
    for i in range(len(seq)):
        present = seq.presence[i] > 0
        online += scorer.push(
            int(seq.t_ms[i]),
            seq.landmarks[i] if present else None,
            seq.visibility[i] if present else None,
        )
    assert len(online) == len(offline) > 10
    assert sum(sc.p > 0 for sc in offline) > len(offline) // 2  # the model path is exercised
    for a, b in zip(online, offline, strict=True):
        assert a.end_ms == b.end_ms
        assert a.p == b.p  # bit-identical
    assert len(scorer._t) < 60  # the buffer is trimmed


def test_stream_ignores_out_of_order_frames() -> None:
    scorer = StreamScorer(_predict, SPEC, aspect=1.0)
    lm = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    vis = np.ones(NUM_LANDMARKS, dtype=np.float32)
    scorer.push(100, lm, vis)
    assert scorer.push(100, lm, vis) == []
    assert scorer.push(50, lm, vis) == []


CFG = PolicyConfig(
    ema_alpha=1.0, enter_threshold=0.6, exit_threshold=0.4, k=2, n=3, cooldown_s=10, reset_gap_s=1.0
)


def test_policy_k_of_n_and_hysteresis() -> None:
    pol = AlertPolicy(CFG)
    states = [pol.update(t * 0.25, p).state for t, p in enumerate([0.1, 0.7, 0.2, 0.7, 0.5, 0.3])]
    # 0.7 once is not enough (k=2); the second 0.7 within n=3 starts the event;
    # 0.5 keeps it (above exit 0.4); 0.3 ends it.
    assert states == ["normal", "watch", "normal", "fall", "fall", "normal"]
    events = pol.finish()
    assert len(events) == 1
    assert events[0].start_s == 0.75
    assert events[0].end_s == 1.25
    assert events[0].peak == 0.7


def test_policy_cooldown_and_reset_gap() -> None:
    times = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    scores = [0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1]
    # second burst comes within the 10 s cooldown: no second event
    assert len(run_policy(CFG, times, scores)) == 1
    # a gap longer than reset_gap_s closes the event and clears history
    pol = AlertPolicy(CFG)
    pol.update(0.0, 0.9)
    pol.update(0.25, 0.9)
    assert pol.in_event
    out = pol.update(5.0, 0.9)
    assert out.event_ended
    assert out.state == "watch"  # history cleared: one high score is not enough
    assert pol.events[0].end_s == 0.25


def test_policy_smoothing_and_bad_input() -> None:
    pol = AlertPolicy(PolicyConfig(ema_alpha=0.5))
    assert pol.update(0.0, 1.0).smoothed == 1.0
    assert pol.update(0.25, 0.0).smoothed == 0.5
    assert pol.update(0.5, float("nan")).p == 0.0
    before = pol.update(0.75, 0.2)
    assert pol.update(0.5, 0.9) is before  # out of order: ignored


def test_policy_config_validation() -> None:
    with pytest.raises(ValueError, match="exit_threshold"):
        PolicyConfig(enter_threshold=0.3, exit_threshold=0.5)
    with pytest.raises(ValueError, match="k must not exceed n"):
        PolicyConfig(k=4, n=3)


def test_unscorable_windows_score_zero_without_calling_the_model() -> None:
    seq = _random_sequence(3)
    empty = PoseSequence(seq.t_ms, seq.landmarks, seq.visibility, np.zeros(len(seq), np.float32))
    calls: list[int] = []

    def predict(x: np.ndarray) -> float:
        calls.append(1)
        return 0.9

    scores = score_sequence(empty, predict, SPEC, aspect=1.0)
    assert scores
    assert all(s.p == 0.0 for s in scores)
    assert not calls
