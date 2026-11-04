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
        assert a.left_view == b.left_view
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


def _walk_out(edge: bool) -> PoseSequence:
    """A person seen for 3 s, then gone; last seen at the image border if ``edge``."""
    t = np.arange(0, 6000, 40, dtype=np.int64)
    pres = (t < 3000).astype(np.float32)
    lms = np.full((t.size, NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
    if edge:
        lms[:, :, 1] = np.clip(0.5 + t / 5000.0, 0, 1.1)[:, None]  # reaches the border at 3 s
    lms[pres == 0] = np.nan
    vis = np.ones((t.size, NUM_LANDMARKS), dtype=np.float32)
    return PoseSequence(t, lms, vis, pres)


@pytest.mark.parametrize("edge", [True, False])
def test_left_view_only_when_last_seen_at_the_border(edge: bool) -> None:
    seq = _walk_out(edge)
    scores = score_sequence(seq, lambda x: 0.5, SPEC, aspect=1.0)
    gone = {round(s.end_ms) for s in scores if s.left_view}
    if not edge:
        assert not gone  # lost in the middle of the picture (e.g. lying on the floor)
        return
    assert min(gone) >= 3000 - 40 + 500  # absent for at least EXIT_ABSENT_S
    assert max(gone) <= 3000 + SPEC.window_s * 1000  # only while the exit is recent
    scorer = StreamScorer(lambda x: 0.5, SPEC, aspect=1.0)
    online = []
    for i in range(len(seq)):
        present = seq.presence[i] > 0
        online += scorer.push(
            int(seq.t_ms[i]),
            seq.landmarks[i] if present else None,
            seq.visibility[i] if present else None,
        )
    assert [s.left_view for s in online] == [s.left_view for s in scores]


CONFIRM = CFG.model_copy(update={"confirm_s": 1.0})


def test_confirmation_delays_the_alert() -> None:
    times = [0.25 * i for i in range(40)]
    scores = [0.9 if 2.0 <= t < 3.0 else 0.0 for t in times]
    (event,) = run_policy(CONFIRM, times, scores)
    (plain,) = run_policy(CFG, times, scores)
    assert event.start_s == pytest.approx(plain.start_s + 1.0)


def test_confirmation_drops_the_alert_when_the_person_walks_out() -> None:
    times = [0.25 * i for i in range(40)]
    scores = [0.9 if 2.0 <= t < 3.0 else 0.0 for t in times]
    left = [t >= 3.0 for t in times]
    assert run_policy(CONFIRM, times, scores, left) == []
    # scores stay high after the person has gone (the model sees the last held frames)
    late = [0.9 if 2.0 <= t < 4.5 else 0.0 for t in times]
    assert run_policy(CONFIRM, times, late, left) == []
    short = times[:16]  # recording ends while the person is out of view
    assert run_policy(CONFIRM, short, late[:16], left[:16]) == []
    pol = AlertPolicy(CONFIRM)
    states = [pol.update(t, p, g).state for t, p, g in zip(times, scores, left, strict=True)]
    assert "watch" in states
    assert "fall" not in states


def test_pending_alert_is_raised_when_the_recording_ends() -> None:
    times = [0.25 * i for i in range(10)]
    scores = [0.0] * 8 + [0.9, 0.9]
    (event,) = run_policy(CONFIRM, times, scores)
    assert event.start_s == times[-1]


def test_disagreeing_members_do_not_start_an_alert() -> None:
    gated = CFG.model_copy(update={"max_spread": 0.1})
    times = [0.25 * i for i in range(8)]
    scores = [0.1, 0.7, 0.7, 0.7, 0.1, 0.1, 0.1, 0.1]
    unsure = [0.0, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0]
    assert len(run_policy(CFG, times, scores, spread=unsure)) == 1  # gate off
    assert run_policy(gated, times, scores, spread=unsure) == []
    sure = [0.05] * len(times)
    assert len(run_policy(gated, times, scores, spread=sure)) == 1
    pol = AlertPolicy(gated)
    assert pol.update(0.0, 0.9, spread=0.3).spread == 0.3
    with pytest.raises(ValueError, match="greater than 0"):
        PolicyConfig(max_spread=0.0)


def test_scores_carry_the_predictors_spread() -> None:
    seq = _random_sequence(0)

    def with_spread(x: np.ndarray) -> tuple[float, float]:
        return _predict(x), 0.125

    plain = score_sequence(seq, _predict, SPEC, aspect=4 / 3)
    scored = score_sequence(seq, with_spread, SPEC, aspect=4 / 3)
    assert [s.p for s in scored] == [s.p for s in plain]
    assert all(s.spread == 0.0 for s in plain)
    assert {s.spread for s in scored if s.p > 0} == {0.125}
