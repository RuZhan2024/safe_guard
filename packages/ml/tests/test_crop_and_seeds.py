"""Crop-view extraction, a second training view, and comparing runs over seeds."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.poses import NUM_LANDMARKS
from safe_guard_ml.cli_config import smoke_config
from safe_guard_ml.compare_runs import collect, render
from safe_guard_ml.extract import CROP_MIN, FramePose, crop_regions, detect_in_region
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.pipeline import run_experiment

from .test_pipeline_numpy import fake_predict, fake_train


def test_crop_regions_enlarge_hold_and_clip() -> None:
    boxes = {0: (0.4, 0.3, 0.6, 0.7), 1: (0.4, 0.3, 0.6, 0.7), 2: (0.4, 0.3, 0.6, 0.7),
             5: (0.9, 0.8, 1.0, 1.0)}  # fmt: skip
    regions = crop_regions(boxes, 30)
    r0 = regions[0]
    assert r0 is not None
    assert r0[0] < 0.4  # enlarged
    assert r0[2] > 0.6
    assert all(0.0 <= v <= 1.0 for r in regions if r for v in r)  # inside the frame
    assert regions[15] is not None  # within CROP_HOLD of the last box
    assert regions[29] is None  # too far from any box: full frame
    tiny = crop_regions({0: (0.5, 0.5, 0.51, 0.51)}, 1)[0]
    assert tiny is not None
    assert tiny[2] - tiny[0] >= CROP_MIN - 1e-9
    assert crop_regions({}, 3) == [None, None, None]


class CentreLandmarker:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, rgb: np.ndarray, t_ms: int) -> FramePose | None:
        self.shapes.append(rgb.shape)
        lm = np.full((NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
        lm[:, 2] = 0.1
        return FramePose(lm, np.ones(NUM_LANDMARKS, dtype=np.float32))


def test_landmarks_are_mapped_back_to_the_full_frame() -> None:
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    lm = CentreLandmarker()
    pose = detect_in_region(lm, rgb, 0, (0.5, 0.0, 1.0, 0.5))
    assert pose is not None
    assert lm.shapes == [(50, 100, 3)]
    np.testing.assert_allclose(pose.landmarks[0], [0.75, 0.25, 0.05], atol=1e-6)
    full = detect_in_region(lm, rgb, 1, None)
    assert full is not None
    np.testing.assert_allclose(full.landmarks[0], [0.5, 0.5, 0.1], atol=1e-6)


def test_crop_view_adds_training_windows_only(tmp_path: Path) -> None:
    make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=6)
    shutil.copytree(tmp_path / "poses", tmp_path / "poses-crop")
    seen: dict[str, int] = {}

    def train(cfg, train_set, val_set, run_dir, log):  # type: ignore[no-untyped-def]
        seen["train"], seen["val"] = len(train_set), len(val_set)
        return fake_train(cfg, train_set, val_set, run_dir, log)

    def run(views: list[str]) -> None:
        cfg = smoke_config()
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"train_views": views})})
        run_experiment(
            cfg,
            index_file=tmp_path / "index.jsonl",
            poses_dir=tmp_path / "poses",
            runs_dir=tmp_path / "runs",
            log=lambda _m: None,
            train_fn=train,
            predict_fn=fake_predict,
        )

    run(["full"])
    single = dict(seen)
    run(["full", "crop"])
    assert seen["train"] == 2 * single["train"]
    assert seen["val"] == single["val"]  # validation never uses the crop view

    shutil.rmtree(tmp_path / "poses-crop")
    with pytest.raises(FileNotFoundError, match="extract-poses --crop"):
        run(["full", "crop"])


def _fake_run(root: Path, name: str, val_ap: float, val_correct: int) -> None:
    run = root / name
    run.mkdir(parents=True)
    res = {
        "val": {"n_detected": 29, "n_falls": 29, "adl_clips_with_alert": 46 - val_correct,
                "n_adl_clips": 17, "correct_clips": val_correct, "n_clips": 46},
        "replay test": {"n_detected": 8, "n_falls": 12, "adl_clips_with_alert": 1,
                        "n_adl_clips": 12, "correct_clips": 19, "n_clips": 24},
    }  # fmt: skip
    (run / "metrics.json").write_text(
        json.dumps({"best_val_ap": val_ap, "results": {"balanced": res}}), encoding="utf-8"
    )


def test_compare_runs_over_seeds(tmp_path: Path) -> None:
    _fake_run(tmp_path, "20261104-010000-mixed_tcn_s1", 0.94, 45)
    _fake_run(tmp_path, "20261104-010100-mixed_tcn_s2", 0.96, 46)
    _fake_run(tmp_path, "20261104-010200-mixed_tcn_s2", 0.90, 44)  # newer run of seed 2 wins
    _fake_run(tmp_path, "20261104-010300-mixed_tcn_crop_s1", 0.97, 46)
    _fake_run(tmp_path, "20261103-222528-mixed_tcn", 0.5, 1)  # no seed suffix: ignored
    groups = collect(tmp_path, ["mixed_tcn", "mixed_tcn_crop"])
    assert [len(g.rows) for g in groups] == [2, 1]
    assert sorted(r["val_ap"] for r in groups[0].rows) == [0.90, 0.94]
    text = render(groups)
    assert "| mixed_tcn | 2 | 0.920 ± 0.028 |" in text
    assert "| mixed_tcn_crop | 1 | 0.970 ± 0.000 |" in text
