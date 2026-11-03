"""Built-in experiment configurations used by commands and tests."""

from __future__ import annotations

from safe_guard_ml.experiment import ExperimentConfig


def smoke_config() -> ExperimentConfig:
    """Tiny, fast configuration for the synthetic dataset (``sg-ml smoke``, CI)."""
    return ExperimentConfig.model_validate(
        {
            "name": "smoke",
            "data": {"train": ["synthetic"], "val": ["synthetic"], "test": ["synthetic"]},
            "model": {"channels": 16, "levels": 2},
            "train": {"epochs": 3, "batch_size": 64, "patience": 3},
            "policy": {"ema_alpha": [0.5, 1.0], "enter": [0.5, 0.7], "k_of_n": [[1, 1], [2, 3]]},
        }
    )
