from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safe_guard_core.bundle import (
    BundleError,
    BundleManifest,
    ModelBundle,
    PoseModelRef,
    Provenance,
    sha256_file,
    sigmoid,
    write_golden,
)
from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import PolicyConfig

SPEC = FeatureSpec(window_s=0.4, rate_hz=10)  # 4 frames


def _weights(x: np.ndarray) -> np.ndarray:
    return x.sum(axis=(1, 2)).astype(np.float64) * 0.1


def _bundle(tmp_path: Path) -> Path:
    (tmp_path / "model.onnx").write_bytes(b"not really onnx")
    x = np.random.default_rng(0).normal(size=(6, SPEC.n_frames, SPEC.n_features)).astype(np.float32)
    write_golden(tmp_path, x, _weights(x))
    BundleManifest(
        name="test",
        version="1.0.0",
        created_utc="2026-11-03T00:00:00+00:00",
        model_sha256=sha256_file(tmp_path / "model.onnx"),
        opset=18,
        features=SPEC,
        pose_model=PoseModelRef(name="pose", version=1, sha256="a" * 64, url="https://x"),
        temperature=2.0,
        presets={"balanced": PolicyConfig(confirm_s=1.5)},
        provenance=Provenance(run="r", experiment="e"),
    ).write(tmp_path)
    return tmp_path


def test_manifest_round_trip(tmp_path: Path) -> None:
    b = ModelBundle.load(_bundle(tmp_path))
    assert b.spec == SPEC
    assert b.policy().confirm_s == 1.5
    assert b.manifest.gates_passed  # no gates recorded
    with pytest.raises(BundleError, match="unknown preset"):
        b.policy("nope")


def test_model_hash_is_checked(tmp_path: Path) -> None:
    path = _bundle(tmp_path)
    (path / "model.onnx").write_bytes(b"tampered")
    with pytest.raises(BundleError, match="sha256"):
        ModelBundle.load(path)


def test_golden_check(tmp_path: Path) -> None:
    b = ModelBundle.load(_bundle(tmp_path))
    assert b.check_golden(_weights) == 0.0
    with pytest.raises(BundleError, match="golden check failed"):
        b.check_golden(lambda x: _weights(x) + 0.01)


def test_temperature_and_sigmoid() -> None:
    assert sigmoid(np.array([0.0]))[0] == 0.5
    assert np.isfinite(sigmoid(np.array([-1e4, 1e4]))).all()


def test_default_preset_must_exist() -> None:
    with pytest.raises(ValueError, match="default preset"):
        BundleManifest(
            name="t",
            version="1",
            created_utc="x",
            model_sha256="b" * 64,
            opset=18,
            features=SPEC,
            pose_model=PoseModelRef(name="p", version=1, sha256="a" * 64, url="u"),
            temperature=1.0,
            presets={"other": PolicyConfig()},
            provenance=Provenance(run="r", experiment="e"),
        )


def test_members_spread(tmp_path: Path) -> None:
    b = ModelBundle.load(_bundle(tmp_path))
    assert b.manifest.members_name is None
    agree = np.zeros((1, 3))
    split = np.array([[-20.0, 0.0, 20.0]])  # p = 0, 0.5, 1 at temperature 2
    assert b.spread(agree)[0] == 0.0
    assert b.spread(split)[0] == pytest.approx(np.std([0.0, 0.5, 1.0]), abs=1e-4)
