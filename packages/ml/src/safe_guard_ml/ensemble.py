"""Seed ensembles (``sg-ml ensemble``).

Training the same experiment with different seeds gives models whose results differ by a
few clips purely by chance. Averaging their logits is the standard way to remove most of
that variance without choosing a "lucky" seed. The ensemble is evaluated like any other
run: temperature, alert presets and metrics are fitted and reported from its own
validation scores, through :func:`safe_guard_ml.pipeline.run_experiment`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from safe_guard_core.features import FeatureSpec
from safe_guard_ml.calibration import average_precision, sigmoid
from safe_guard_ml.experiment import ExperimentConfig, ModelConfig
from safe_guard_ml.model_tcn import Ensemble, build_model, count_parameters
from safe_guard_ml.trainer import TrainResult, predict_logits
from safe_guard_ml.windows import WindowSet

Log = Callable[[str], None]


def load_member(run_dir: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    ckpt: dict[str, Any] = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    if "members" in ckpt:
        raise ValueError(f"{run_dir} is already an ensemble")
    spec = FeatureSpec.model_validate(ckpt["features"])
    model = build_model(spec.n_features, ModelConfig.model_validate(ckpt["model"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def member_configs(runs: Sequence[Path]) -> ExperimentConfig:
    """The members' common config (they must differ only in seed and name)."""
    cfgs = [ExperimentConfig.load(r / "config.yaml") for r in runs]
    base = cfgs[0]
    strip = {"seed", "name", "description"}
    for c in cfgs[1:]:
        if c.model_dump(exclude=strip) != base.model_dump(exclude=strip):
            raise ValueError("ensemble members must share data, features, labels and model")
    return base


@torch.no_grad()
def predict_member_logits(
    model: torch.nn.Module, x: npt.NDArray[np.float32], device: torch.device, batch: int = 512
) -> npt.NDArray[np.float64]:
    """``[N, members]`` logits of an :class:`Ensemble`'s members."""
    if not isinstance(model, Ensemble):
        raise TypeError("not an ensemble")
    model.eval()
    out: list[npt.NDArray[np.float64]] = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i : i + batch])).to(device)
        out.append(model.member_logits(xb).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(model.members)), dtype=np.float64)


def ensemble_train_fn(runs: Sequence[Path]) -> Callable[..., TrainResult]:
    """A ``train_fn`` for :func:`run_experiment` that loads the members instead of training."""

    def train(
        cfg: ExperimentConfig, train_set: WindowSet, val_set: WindowSet, run_dir: Path, log: Log
    ) -> TrainResult:
        members = []
        for r in runs:
            model, ckpt = load_member(r)
            members.append(model)
            log(f"member {r.name}: best val AP {ckpt.get('best_val_ap', float('nan')):.4f}")
        model = Ensemble(members).eval()
        device = torch.device("cpu")
        logits = predict_logits(model, val_set.all_features(), device)
        ap = average_precision(sigmoid(logits), val_set.labels, val_set.weights)
        torch.save(
            {
                "members": [m.state_dict() for m in members],
                "member_runs": [r.name for r in runs],
                "model": cfg.model.model_dump(mode="json"),
                "features": cfg.features.model_dump(mode="json"),
                "best_epoch": 0,
                "best_val_ap": ap,
            },
            run_dir / "model.pt",
        )
        log(f"ensemble of {len(members)}: val AP {ap:.4f}")
        return TrainResult(model, device, 0, ap, [], count_parameters(model))

    return train
