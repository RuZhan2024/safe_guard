"""Training loop (task M2-07)."""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from safe_guard_ml.calibration import average_precision, sigmoid
from safe_guard_ml.experiment import ExperimentConfig
from safe_guard_ml.model_tcn import build_model, count_parameters
from safe_guard_ml.windows import WindowSet

Log = Callable[[str], None]


def pick_device(pref: str) -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _AugmentedWindows(Dataset[tuple[torch.Tensor, float, float]]):
    """Training view of a WindowSet: augmented features, reproducible per (epoch, index)."""

    def __init__(self, windows: WindowSet, cfg: ExperimentConfig) -> None:
        self.windows = windows
        self.cfg = cfg
        self.epoch = 0
        self.keep = [i for i, s in enumerate(windows.samples) if s.weight > 0]

    def __len__(self) -> int:
        return len(self.keep)

    def __getitem__(self, j: int) -> tuple[torch.Tensor, float, float]:
        i = self.keep[j]
        rng = np.random.default_rng((self.cfg.seed, self.epoch, i))
        x = self.windows.features(i, rng=rng, augment=self.cfg.augment)
        s = self.windows.samples[i]
        return torch.from_numpy(x), float(s.label), float(s.weight)


@torch.no_grad()
def predict_logits(
    model: nn.Module, x: npt.NDArray[np.float32], device: torch.device, batch: int = 512
) -> npt.NDArray[np.float64]:
    model.eval()
    out: list[npt.NDArray[np.float64]] = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i : i + batch])).to(device)
        out.append(model(xb).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,), dtype=np.float64)


@dataclass
class TrainResult:
    model: nn.Module
    device: torch.device
    best_epoch: int
    best_val_ap: float
    history: list[dict[str, float]] = field(default_factory=list[dict[str, float]])
    parameters: int = 0


def train(
    cfg: ExperimentConfig,
    train_set: WindowSet,
    val_set: WindowSet,
    run_dir: Path,
    log: Log = print,
) -> TrainResult:
    seed_everything(cfg.seed)
    device = pick_device(cfg.train.device)
    model = build_model(cfg.features.n_features, cfg.model).to(device)
    n_params = count_parameters(model)
    log(f"model: {cfg.model.kind}, {n_params:,} parameters, device {device}")

    data = _AugmentedWindows(train_set, cfg)
    y = train_set.labels[data.keep]
    n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
    if n_pos == 0:
        raise ValueError("training set has no positive windows")
    pos_weight = torch.tensor(n_neg / n_pos, device=device)
    log(f"training windows: {len(data)} ({n_pos:.0f} positive), pos_weight {n_neg / n_pos:.2f}")

    loader = DataLoader(
        data,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,  # augmentation is light; worker processes are slow to start on Windows
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    val_x = val_set.all_features()
    val_y, val_w = val_set.labels, val_set.weights
    best_ap, best_epoch, best_state = -math.inf, -1, copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []
    stale = 0
    for epoch in range(cfg.train.epochs):
        data.epoch = epoch
        model.train()
        started, total, count = time.perf_counter(), 0.0, 0.0
        for xb, yb, wb in loader:
            xb = xb.to(device)
            yb = yb.float().to(device)
            wb = wb.float().to(device)
            loss = (loss_fn(model(xb), yb) * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.train.grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            total += float(loss.detach()) * len(xb)
            count += len(xb)
        sched.step()
        logits = predict_logits(model, val_x, device)
        probs = sigmoid(logits)
        ap = average_precision(probs, val_y, val_w)
        row = {
            "epoch": float(epoch + 1),
            "train_loss": total / max(count, 1.0),
            "val_ap": ap,
            "lr": float(sched.get_last_lr()[0]),
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        improved = not math.isnan(ap) and ap > best_ap + 1e-6
        if improved:
            best_ap, best_epoch, stale = ap, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        log(
            f"epoch {epoch + 1:3d}  loss {row['train_loss']:.4f}  val AP {ap:.4f}"
            f"{'  *' if improved else ''}  ({row['seconds']:.1f}s)"
        )
        if stale >= cfg.train.patience:
            log(f"early stop: no improvement for {cfg.train.patience} epochs")
            break

    model.load_state_dict(best_state)
    with (run_dir / "history.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in history:
            fh.write(json.dumps(row) + "\n")
    checkpoint: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "model": cfg.model.model_dump(mode="json"),
        "features": cfg.features.model_dump(mode="json"),
        "best_epoch": best_epoch,
        "best_val_ap": best_ap,
    }
    torch.save(checkpoint, run_dir / "model.pt")
    return TrainResult(model, device, best_epoch, best_ap, history, n_params)
