from __future__ import annotations

import numpy as np
import pytest

from safe_guard_core.features import (
    BODY13,
    FeatureSpec,
    featurize,
    resample_window,
    window_ends,
    window_features,
)
from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_core.skeleton import L

SPEC = FeatureSpec(rate_hz=10, window_s=1.0, stride_s=0.5, max_gap_s=0.3, hold_s=0.15)


def standing(n: int, fps: float = 10.0, drop_from: int | None = None) -> PoseSequence:
    """Upright figure; from ``drop_from`` the whole body slides down 0.02 per frame."""
    rng = np.random.default_rng(1)
    base = rng.uniform(0.3, 0.7, size=(NUM_LANDMARKS, 3)).astype(np.float32)
    base[L.LEFT_SHOULDER, :2] = (0.45, 0.30)
    base[L.RIGHT_SHOULDER, :2] = (0.55, 0.30)
    base[L.LEFT_HIP, :2] = (0.47, 0.55)
    base[L.RIGHT_HIP, :2] = (0.53, 0.55)
    lms = np.repeat(base[None], n, axis=0)
    if drop_from is not None:
        for i in range(drop_from, n):
            lms[i, :, 1] += 0.02 * min(i - drop_from + 1, 12)
    return PoseSequence(
        t_ms=np.round(np.arange(n) * 1000 / fps).astype(np.int64),
        landmarks=lms,
        visibility=np.full((n, NUM_LANDMARKS), 0.9, dtype=np.float32),
        presence=np.ones(n, dtype=np.float32),
    )


def test_spec_layout() -> None:
    assert SPEC.n_frames == 10
    assert len(SPEC.feature_names()) == SPEC.n_features == 5 * len(BODY13) + 3


def test_resample_interpolates_short_gaps_and_holds() -> None:
    seq = standing(20)
    pres = seq.presence.copy()
    pres[5:7] = 0  # 0.2 s gap: interpolated
    pres[10:16] = 0  # 0.6 s gap: invalid
    seq2 = PoseSequence(seq.t_ms, seq.landmarks, seq.visibility, pres)
    win = resample_window(seq2, end_ms=1900, spec=SPEC, aspect=1.0)  # grid 1.0..1.9 s
    # grid 1.0..1.9 s; frames 1.0-1.5 s are missing (0.7 s gap > max_gap_s)
    assert win.valid.tolist() == [False] * 6 + [True] * 4
    early = resample_window(seq2, end_ms=900, spec=SPEC, aspect=1.0)
    assert early.valid.all()
    # hold: last detection at 0.9 s, window end 1.0 s (0.1 s <= hold_s) is still valid
    held = resample_window(seq2, end_ms=1000, spec=SPEC, aspect=1.0)
    assert held.valid[-1]


def test_features_are_causal() -> None:
    seq = standing(30)
    short = PoseSequence(seq.t_ms[:16], seq.landmarks[:16], seq.visibility[:16], seq.presence[:16])
    np.testing.assert_array_equal(
        window_features(seq, 1500, SPEC, 1.0), window_features(short, 1500, SPEC, 1.0)
    )


def test_position_features_ignore_translation_and_scale() -> None:
    seq = standing(15)
    moved = seq.landmarks.copy()
    moved[:, :, :2] = moved[:, :, :2] * 0.5 + 0.2
    seq2 = PoseSequence(seq.t_ms, moved, seq.visibility, seq.presence)
    a = window_features(seq, 1400, SPEC, 1.0)
    b = window_features(seq2, 1400, SPEC, 1.0)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_fall_shows_as_hip_drop_and_velocity() -> None:
    seq = standing(30, drop_from=15)
    f = window_features(seq, 2500, SPEC, 1.0)  # window 1.6..2.5 s, dropping throughout
    names = SPEC.feature_names()
    hip_y = f[:, names.index(f"pos_y_{L.LEFT_HIP}")]
    vel_y = f[:, names.index(f"vel_y_{L.LEFT_HIP}")]
    assert hip_y[-1] > hip_y[0] + 0.5  # image y grows downwards (torso length 0.25)
    assert (vel_y[1:10] > 0).all()
    still = window_features(seq, 1400, SPEC, 1.0)
    assert np.abs(still[:, names.index(f"vel_y_{L.LEFT_HIP}")]).max() < 1e-4
    assert still[:, names.index("torso_cos")].min() > 0.9  # upright


def test_no_detections_gives_zeros() -> None:
    seq = standing(15)
    empty = PoseSequence(seq.t_ms, seq.landmarks, seq.visibility, np.zeros(15, dtype=np.float32))
    f = window_features(empty, 1400, SPEC, 1.0)
    assert f.shape == (SPEC.n_frames, SPEC.n_features)
    assert not f.any()
    assert not featurize(resample_window(empty, 1400, SPEC, 1.0), SPEC).any()


def test_window_ends() -> None:
    ends = window_ends(standing(31), SPEC)  # 0..3.0 s
    assert ends.tolist() == [1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    assert window_ends(standing(5), SPEC).size == 0


def test_feature_spec_defaults() -> None:
    spec = FeatureSpec()
    assert spec.n_frames == 50
    with pytest.raises(ValueError, match="greater than 0"):
        FeatureSpec(rate_hz=0)


def test_body_cut_off_by_the_frame_is_not_usable() -> None:
    from safe_guard_core.features import scorable, usable_frames

    seq = standing(15)
    lms = seq.landmarks.copy()
    lms[8:, L.LEFT_ANKLE, 1] = 1.2  # ankles and knees below the image edge
    lms[8:, L.RIGHT_ANKLE, 1] = 1.2
    lms[8:, L.LEFT_KNEE, 1] = 1.05
    vis = seq.visibility.copy()
    vis[:4, L.LEFT_HIP] = 0.1  # one hidden joint is tolerated
    cut = PoseSequence(seq.t_ms, lms, vis, seq.presence)
    assert usable_frames(cut, SPEC).all()  # the in-frame check is off by default
    gated = SPEC.model_copy(update={"min_core_in_frame": 0.75, "min_core_visibility": 0.5})
    usable = usable_frames(cut, gated)
    assert usable[:8].all()
    assert not usable[8:].any()
    early = window_features(cut, 700, gated, 1.0)
    late = window_features(cut, 1400, gated, 1.0)  # only frames 5-7 usable, then held 0.15 s
    assert scorable(early, gated)
    assert not scorable(late, gated)


BODY = SPEC.model_copy(update={"center": "frame"})
BODY_ROOT = SPEC.model_copy(update={"center": "frame", "root_velocity": True})


def test_body_centred_features_ignore_moving_through_the_picture() -> None:
    """A whole body sliding down the image (walking towards a high camera) is a fall-like
    hip drop in window-centred features, and nothing at all in body-centred ones."""
    seq = standing(30, drop_from=15)
    names = BODY.feature_names()
    f = window_features(seq, 2500, BODY, 1.0)
    vel = [names.index(n) for n in names if n.startswith("vel_")]
    pos = [names.index(n) for n in names if n.startswith("pos_")]
    assert np.abs(f[:, vel]).max() < 1e-4
    still = window_features(seq, 1400, BODY, 1.0)
    np.testing.assert_allclose(f[:, pos], still[:, pos], atol=1e-5)  # same shape throughout
    assert f[0, names.index(f"pos_y_{L.LEFT_HIP}")] == pytest.approx(0.0, abs=1e-6)


def test_root_velocity_keeps_the_body_movement_separately() -> None:
    seq = standing(30, drop_from=15)
    names = BODY_ROOT.feature_names()
    assert BODY_ROOT.n_features == SPEC.n_features + 2 == len(names)
    assert names[-3:] == ["root_vel_x", "root_vel_y", "valid"]
    f = window_features(seq, 2500, BODY_ROOT, 1.0)
    assert (f[1:, names.index("root_vel_y")] > 0).all()  # moving down the image
    assert np.abs(f[:, names.index("root_vel_x")]).max() < 1e-4


def test_body_centred_features_see_a_change_of_posture() -> None:
    seq = standing(30)
    lying = seq.landmarks.copy()
    lying[15:, L.LEFT_SHOULDER, :2] = (0.25, 0.53)  # torso turns horizontal
    lying[15:, L.RIGHT_SHOULDER, :2] = (0.25, 0.57)
    turned = PoseSequence(seq.t_ms, lying, seq.visibility, seq.presence)
    names = BODY.feature_names()
    f = window_features(turned, 1900, BODY, 1.0)
    sx = f[:, names.index(f"pos_x_{L.LEFT_SHOULDER}")]
    assert sx[-1] < sx[0] - 0.5
    assert f[-1, names.index("torso_cos")] < 0.3  # no longer upright
