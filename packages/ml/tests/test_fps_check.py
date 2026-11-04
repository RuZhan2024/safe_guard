"""Frame-rate check: frame dropping and the runtime path with a stand-in model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import PolicyConfig
from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_ml.fixtures import DATASET, make_fixture_dataset
from safe_guard_ml.fps_check import RateResult, clip_sets, render, subsample
from safe_guard_ml.index import ClipIndex
from safe_guard_ml.metrics import MatchConfig
from safe_guard_ml.release import runtime_evaluate


def _seq(fps: float, seconds: float) -> PoseSequence:
    n = int(seconds * fps)
    t = np.round(np.arange(n) * 1000.0 / fps).astype(np.int64)
    lms = np.full((n, NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
    return PoseSequence(
        t, lms, np.ones((n, NUM_LANDMARKS), np.float32), np.ones(n, np.float32), {"a": 1}
    )


def test_subsample_keeps_one_frame_per_slot() -> None:
    seq = _seq(25.0, 10.0)
    for fps in (15.0, 10.0, 7.5, 5.0):
        out = subsample(seq, fps)
        assert abs(len(out) - 10.0 * fps) <= 1
        assert np.all(np.diff(out.t_ms) >= 1000.0 / 25.0)
        assert out.t_ms[0] == seq.t_ms[0]
        assert out.meta == {"a": 1}
    assert subsample(seq, 0) is seq
    assert subsample(seq, 30.0) is seq  # already slower than asked


def _predict(x: npt.NDArray[np.float32]) -> float:
    # any deterministic score in [0, 1]; the test checks the plumbing, not the model
    return float(1.0 / (1.0 + np.exp(-(np.abs(x).mean() * 10.0 - 5.0))))


def test_runtime_evaluate_with_dropped_frames(tmp_path: Path) -> None:
    index_file = tmp_path / "index.jsonl"
    make_fixture_dataset(tmp_path / "poses", index_file, n_per_class=5)
    sets = clip_sets(ClipIndex.read_jsonl(index_file), [DATASET, "missing"])
    assert set(sets) == {f"{DATASET} val", f"{DATASET} test"}
    spec = FeatureSpec()
    seen: list[int] = []

    def drop(seq: PoseSequence) -> PoseSequence:
        out = subsample(seq, 5.0)
        seen.append(len(out))
        return out

    metrics, rows = runtime_evaluate(
        sets, tmp_path / "poses", _predict, spec, PolicyConfig(), MatchConfig(), transform=drop
    )
    assert len(seen) == len(rows) == sum(len(v) for v in sets.values())
    assert set(metrics) == set(sets)
    text = render([RateResult(5.0, metrics)], "t")
    assert "| 5 frames/s |" in text
