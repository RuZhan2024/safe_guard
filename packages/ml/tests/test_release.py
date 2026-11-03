"""Release logic without torch: gates, parity inputs and the runtime evaluation path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from safe_guard_core.bundle import sigmoid
from safe_guard_core.policy import PolicyConfig
from safe_guard_ml.cli_config import smoke_config
from safe_guard_ml.fixtures import make_fixture_dataset
from safe_guard_ml.index import ClipIndex
from safe_guard_ml.metrics import MatchConfig
from safe_guard_ml.pipeline import run_experiment
from safe_guard_ml.release import check_gates, golden_subset, parity_inputs, runtime_evaluate
from safe_guard_ml.windows import WindowSet

from .test_pipeline_numpy import fake_predict, fake_train


def test_gates() -> None:
    good = {
        "caucafall test": {
            "recall": 1.0,
            "n_detected": 10,
            "n_falls": 10,
            "correct_clips": 19,
            "n_clips": 20,
        },
        "replay test": {"correct_clips": 23, "n_detected": 12, "n_falls": 12, "n_clips": 24},
    }
    assert all(g.passed for g in check_gates(good))
    missed = {**good, "replay test": {**good["replay test"], "n_detected": 11, "correct_clips": 23}}
    assert [g.passed for g in check_gates(missed)] == [True, False]
    assert not check_gates({})[0].passed  # a set that was not evaluated fails


def test_runtime_path_reproduces_the_training_evaluation(tmp_path: Path) -> None:
    """Streaming each clip frame by frame through StreamScorer + AlertPolicy gives the same
    clip results as the pipeline's batch evaluation."""
    make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=6)
    cfg = smoke_config()
    run_dir = run_experiment(
        cfg,
        index_file=tmp_path / "index.jsonl",
        poses_dir=tmp_path / "poses",
        runs_dir=tmp_path / "runs",
        log=lambda _m: None,
        train_fn=fake_train,
        predict_fn=fake_predict,
    )
    temperature = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))[
        "temperature"
    ]
    import yaml

    policy = PolicyConfig.model_validate(
        yaml.safe_load((run_dir / "policy.yaml").read_text(encoding="utf-8"))["balanced"]
    )
    column = fake_train(cfg, None, None, run_dir, None).model

    def predict(feats: np.ndarray) -> float:
        return float(sigmoid(fake_predict(column, feats[None], None) / temperature)[0])

    index = ClipIndex.read_jsonl(tmp_path / "index.jsonl")
    clips = {"synthetic test": [c for c in index if c.split == "test"]}
    match = MatchConfig(pre_s=cfg.policy.match_pre_s, post_s=cfg.policy.match_post_s)
    runtime, rows = runtime_evaluate(
        clips, tmp_path / "poses", predict, cfg.features, policy, match
    )
    trained = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["results"][
        "balanced"
    ]["synthetic test"]
    for key in (
        "n_detected",
        "n_falls",
        "correct_clips",
        "adl_clips_with_alert",
        "false_alerts_adl",
    ):
        assert runtime["synthetic test"][key] == trained[key], key
    assert len(rows) == len(clips["synthetic test"])
    assert sum(r["correct"] for r in rows) == runtime["synthetic test"]["correct_clips"]


def test_parity_inputs_and_golden(tmp_path: Path) -> None:
    make_fixture_dataset(tmp_path / "poses", tmp_path / "index.jsonl", n_per_class=6)
    cfg = smoke_config()
    index = ClipIndex.read_jsonl(tmp_path / "index.jsonl")
    ws = WindowSet(
        [c for c in index if c.split == "val"], tmp_path / "poses", cfg.features, cfg.labels
    )
    x, pos = parity_inputs(ws, n=40)
    assert len(x) == 40
    assert pos.any()
    assert (~pos).any()
    assert x.shape[1:] == (cfg.features.n_frames, cfg.features.n_features)
    gold = golden_subset(pos, k=3)
    assert pos[gold].sum() == 3
    assert (~pos[gold]).sum() == 3
