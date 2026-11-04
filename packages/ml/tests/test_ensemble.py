"""Seed ensembles: evaluated like a run and exported as one ONNX graph. Needs torch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from safe_guard_core.bundle import PoseModelRef  # noqa: E402
from safe_guard_ml.cli_config import smoke_config  # noqa: E402
from safe_guard_ml.ensemble import ensemble_train_fn, member_configs  # noqa: E402
from safe_guard_ml.fixtures import make_fixture_dataset  # noqa: E402
from safe_guard_ml.pipeline import run_experiment  # noqa: E402
from safe_guard_ml.trainer import predict_logits  # noqa: E402


def test_ensemble_of_two_seeds(tmp_path: Path) -> None:
    index = tmp_path / "index.jsonl"
    make_fixture_dataset(tmp_path / "poses", index, n_per_class=6)
    base = smoke_config()

    def run(update: dict[str, Any], train_fn: Any = None, predict_fn: Any = None) -> Path:
        return run_experiment(
            base.model_copy(update=update),
            index_file=index,
            poses_dir=tmp_path / "poses",
            runs_dir=tmp_path / "runs",
            log=lambda _m: None,
            train_fn=train_fn,
            predict_fn=predict_fn,
        )

    members = [run({"seed": s, "name": f"smoke_s{s}"}) for s in (1, 2)]
    cfg = member_configs(members)
    ens = run({"name": "smoke_ens"}, ensemble_train_fn(members), predict_logits)
    ckpt = torch.load(ens / "model.pt", weights_only=True)
    assert len(ckpt["members"]) == 2
    assert (ens / "metrics.json").is_file()
    assert cfg.features == base.features

    other = run(
        update={
            "seed": 3,
            "name": "other_s3",
            "model": base.model.model_copy(update={"channels": 8}),
        }
    )
    with pytest.raises(ValueError, match="must share"):
        member_configs([members[0], other])

    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from safe_guard_ml.export import export_run
    from safe_guard_ml.release import build_bundle

    bundle = build_bundle(
        ens,
        tmp_path / "bundle",
        index_file=index,
        poses_dir=tmp_path / "poses",
        pose_model=PoseModelRef(name="p", version=1, sha256="0" * 64, url="https://x"),
        exporter=export_run,
        log=lambda _m: None,
    )
    assert bundle.check_golden() <= 1e-5
