"""Pipeline test without torch: a hand-made scorer stands in for the trained model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from safe_guard_ml.cli_config import smoke_config
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.pipeline import run_experiment


@dataclass
class FakeResult:
    model: Any
    device: str = "cpu"
    best_epoch: int = 1
    best_val_ap: float = 0.5
    parameters: int = 0


def fake_train(cfg: Any, train_set: Any, val_set: Any, run_dir: Path, log: Any) -> FakeResult:
    names = cfg.features.feature_names()
    return FakeResult(model=names.index("vel_y_23"))  # left-hip vertical velocity


def fake_predict(model: Any, x: np.ndarray, device: Any) -> np.ndarray:
    peak = x[:, :, model].max(axis=1)  # a fall shows a large downward hip speed
    return (peak - 1.0) * 4.0


def test_pipeline_with_stand_in_model(tmp_path: Path) -> None:
    make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=6)
    run_dir = run_experiment(
        smoke_config(),
        index_file=tmp_path / "index.jsonl",
        poses_dir=tmp_path / "poses",
        runs_dir=tmp_path / "runs",
        log=lambda _m: None,
        train_fn=fake_train,
        predict_fn=fake_predict,
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    bal = metrics["results"]["balanced"]
    assert bal["val"]["recall"] == 1.0
    assert bal["synthetic test"]["n_falls"] >= 1
    assert bal["synthetic test"]["window_ap"] > 0.5
    assert metrics["calibration"]["temperature"] > 0
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Alert presets (fitted on validation)" in report
    assert "## False alerts in ADL clips (balanced preset)" in report
    assert (run_dir / "alerts.jsonl").exists()
    with np.load(run_dir / "scores" / "synthetic_test.npz") as z:
        assert any(k.endswith("|p") for k in z.files)
