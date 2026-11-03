from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_core.skeleton import CONNECTIONS, MIRROR, Landmark


def _seq(n: int = 5) -> PoseSequence:
    rng = np.random.default_rng(0)
    pres = np.ones(n, dtype=np.float32)
    pres[2] = 0
    lms = rng.random((n, NUM_LANDMARKS, 3), dtype=np.float32)
    lms[2] = np.nan
    return PoseSequence(
        t_ms=np.arange(n, dtype=np.int64) * 40,
        landmarks=lms,
        visibility=rng.random((n, NUM_LANDMARKS), dtype=np.float32),
        presence=pres,
        meta={"clip_id": "x/y", "video_sha256": "abc"},
    )


def test_round_trip(tmp_path: Path) -> None:
    seq = _seq()
    path = tmp_path / "x" / "y.npz"
    seq.save(path)
    back = PoseSequence.load(path)
    np.testing.assert_array_equal(back.t_ms, seq.t_ms)
    np.testing.assert_array_equal(back.landmarks, seq.landmarks)  # NaNs compare equal here
    assert back.meta == seq.meta
    assert PoseSequence.read_meta(path)["video_sha256"] == "abc"
    assert back.detection_rate == pytest.approx(0.8)
    assert back.duration_s == pytest.approx(0.16)


def test_validation() -> None:
    seq = _seq()
    with pytest.raises(ValueError, match="strictly increasing"):
        PoseSequence(seq.t_ms[::-1].copy(), seq.landmarks, seq.visibility, seq.presence)
    with pytest.raises(ValueError, match="landmarks"):
        PoseSequence(seq.t_ms, seq.landmarks[:, :17], seq.visibility, seq.presence)
    assert len(PoseSequence.empty()) == 0


def test_skeleton_tables() -> None:
    assert len(Landmark) == NUM_LANDMARKS
    assert all(MIRROR[MIRROR[i]] == i for i in range(NUM_LANDMARKS))
    assert MIRROR[Landmark.LEFT_HIP] == Landmark.RIGHT_HIP
    assert MIRROR[Landmark.NOSE] == Landmark.NOSE
    assert all(0 <= a < NUM_LANDMARKS and 0 <= b < NUM_LANDMARKS for a, b in CONNECTIONS)
