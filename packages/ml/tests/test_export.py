"""ONNX export end to end on the synthetic dataset (M3-02 to M3-07). Needs torch and onnx."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from safe_guard_core.bundle import BundleError, ModelBundle, PoseModelRef
from safe_guard_ml.cli_config import smoke_config
from safe_guard_ml.export import export_run
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.pipeline import run_experiment
from safe_guard_ml.release import build_bundle, promote

POSE = PoseModelRef(name="pose_landmarker_heavy", version=1, sha256="0" * 64, url="https://x")


def test_export_bundle_and_promote(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    make_fixture_dataset(tmp_path / "poses", index, n_per_class=6)
    run_dir = run_experiment(
        smoke_config(),
        index_file=index,
        poses_dir=tmp_path / "poses",
        runs_dir=tmp_path / "runs",
        log=lambda _m: None,
    )
    out = tmp_path / "bundle"
    bundle = build_bundle(
        run_dir,
        out,
        index_file=index,
        poses_dir=tmp_path / "poses",
        pose_model=POSE,
        exporter=export_run,
        name="test-fixture",
        log=lambda _m: None,
    )
    m = bundle.manifest
    assert (out / "model.onnx").is_file()
    assert (
        (out / "MODEL_CARD.md").read_text(encoding="utf-8").startswith("# Model card: test-fixture")
    )
    assert bundle.check_golden() <= 1e-5
    assert (m.runtime_metrics["synthetic test"]["n_falls"] or 0) >= 1
    # the runtime path reproduces the training run's clip results
    for key in ("n_detected", "correct_clips"):
        assert m.runtime_metrics["synthetic test"][key] == m.metrics["synthetic test"][key]
    prob, spread = bundle.predictor()(
        np.zeros((m.features.n_frames, m.features.n_features), np.float32)
    )
    assert 0.0 <= prob <= 1.0
    assert spread == 0.0  # a single model
    assert m.members_name is None

    assert not m.gates_passed  # the PLAN.md gates need CAUCAFall and replay results
    with pytest.raises(BundleError, match="gates failed"):
        promote(out, tmp_path / "models", version="0.0.1")
    dest = promote(out, tmp_path / "models", version="0.0.1", accept_failed_gates="test fixture")
    promoted = ModelBundle.load(dest)
    assert promoted.manifest.version == "0.0.1"
    assert promoted.manifest.accepted_failed_gates == "test fixture"
    assert "Promoted with failed gates" in (dest / "MODEL_CARD.md").read_text(encoding="utf-8")
