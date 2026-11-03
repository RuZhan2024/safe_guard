from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.poses import NUM_LANDMARKS, PoseSequence
from safe_guard_ml.compare import DEFAULT_VARIANTS, phase_detection, report, select_clips
from safe_guard_ml.index import Clip


def _seq(presence: list[float], fps: float = 10.0) -> PoseSequence:
    n = len(presence)
    return PoseSequence(
        t_ms=np.round(np.arange(n) * 1000 / fps).astype(np.int64),
        landmarks=np.zeros((n, NUM_LANDMARKS, 3), dtype=np.float32),
        visibility=np.zeros((n, NUM_LANDMARKS), dtype=np.float32),
        presence=np.asarray(presence, dtype=np.float32),
    )


def _clip(cid: str, dataset: str = "d", onset: float = 2.0) -> Clip:
    return Clip.model_validate(
        {"clip_id": cid, "dataset": dataset, "video": "v.avi", "group": cid, "fps": 10,
         "n_frames": 80, "width": 10, "height": 10, "fall_label": "descent",
         "falls": [{"start_s": onset, "end_s": onset + 1}]}
    )  # fmt: skip


def test_phase_detection() -> None:
    # 8 s at 10 fps; onset at 2 s: before = frames 10-19, descent 20-34, floor 35-69
    pres = [1.0] * 20 + [1.0] * 15 + [0.0] * 35 + [1.0] * 10
    d = phase_detection(_seq(pres), 2.0)
    assert d["before"] == pytest.approx(1.0)
    assert d["descent"] == pytest.approx(1.0)
    assert d["floor"] == pytest.approx(0.0)
    assert math.isnan(phase_detection(_seq([1.0] * 5), 10.0)["floor"])


def test_select_and_report(tmp_path: Path) -> None:
    base = tmp_path / "base"
    good, bad = _clip("d/good"), _clip("d/bad", dataset="e")
    _seq([1.0] * 80).save(base / "d" / "good.npz")
    _seq([1.0] * 20 + [0.0] * 60).save(base / "d" / "bad.npz")
    weak, controls = select_clips([good, bad], base, controls=1)
    assert [c.clip_id for c in weak] == ["d/bad"]
    assert [c.clip_id for c in controls] == ["d/good"]

    variants = DEFAULT_VARIANTS[:2]
    for v in variants:
        _seq([1.0] * 80).save(tmp_path / "cmp" / v.name / "d" / "bad.npz")
    text = report(weak + controls, variants, tmp_path / "cmp", {"full-0.50": 0.02}, {"d/good"})
    assert "| full-0.50 | 100% | 100% | 100% | 20.0 |" in text
    assert "d/good *" in text
