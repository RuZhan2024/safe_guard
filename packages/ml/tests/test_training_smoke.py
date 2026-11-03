"""End-to-end smoke test of the training pipeline on synthetic data (M2-16). Needs torch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from safe_guard_ml.cli_config import smoke_config  # noqa: E402
from safe_guard_ml.experiment import ModelConfig  # noqa: E402
from safe_guard_ml.fixtures import make_fixture_dataset  # noqa: E402
from safe_guard_ml.model_tcn import build_model  # noqa: E402
from safe_guard_ml.pipeline import run_experiment  # noqa: E402


def test_tcn_shapes() -> None:
    model = build_model(68, ModelConfig(channels=16, levels=2))
    out = model(torch.zeros(4, 50, 68))
    assert out.shape == (4,)
    with pytest.raises(ValueError, match="odd"):
        build_model(68, ModelConfig(kernel=4))


def test_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=6)
    run_dir = run_experiment(
        smoke_config(),
        index_file=tmp_path / "index.jsonl",
        poses_dir=tmp_path / "poses",
        runs_dir=tmp_path / "runs",
        log=lambda _msg: None,
    )
    for name in (
        "config.yaml",
        "meta.json",
        "model.pt",
        "history.jsonl",
        "calibration.json",
        "policy.yaml",
        "metrics.json",
        "report.md",
        "policy_candidates.jsonl",
    ):
        assert (run_dir / name).exists(), name
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["results"]) == {"balanced", "sensitive", "conservative"}
    assert "synthetic test" in metrics["results"]["balanced"]
    assert "## Results: balanced preset (primary)" in (run_dir / "report.md").read_text(
        encoding="utf-8"
    )
