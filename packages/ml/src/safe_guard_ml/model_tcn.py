"""Temporal convolutional network for window classification (task M2-06).

Input ``[batch, T, F]`` (features from :mod:`safe_guard_core.features`), output one logit
per window. Residual blocks of dilated 1-D convolutions over time; the head pools the
sequence by mean, max and last step. Exportable to ONNX (M3-02).
"""

from __future__ import annotations

import torch
from torch import nn

from safe_guard_ml.experiment import ModelConfig


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TCN(nn.Module):
    def __init__(self, n_features: int, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.kernel % 2 == 0:
            raise ValueError("TCN kernel size must be odd")
        c = cfg.channels
        self.inp = nn.Sequential(nn.Conv1d(n_features, c, 1), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(
            *[TemporalBlock(c, cfg.kernel, 2**i, cfg.dropout) for i in range(cfg.levels)]
        )
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(3 * c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.inp(x.transpose(1, 2)))
        pooled = torch.cat([h.mean(dim=2), h.amax(dim=2), h[:, :, -1]], dim=1)
        return self.head(pooled).squeeze(1)


class Ensemble(nn.Module):
    """Average of the members' logits (a seed ensemble). Exports as one ONNX graph, so a
    bundle with an ensemble looks to the product exactly like one with a single model."""

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def member_logits(self, x: torch.Tensor) -> torch.Tensor:
        """``[batch, members]``"""
        return torch.stack([m(x) for m in self.members], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.member_logits(x).mean(dim=1)


class EnsembleWithMembers(nn.Module):
    """Export wrapper: the ensemble's logit plus its members' logits (second output), so
    the product can show how much the members agree."""

    def __init__(self, ensemble: Ensemble) -> None:
        super().__init__()
        self.ensemble = ensemble

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        members = self.ensemble.member_logits(x)
        return members.mean(dim=1), members


def build_model(n_features: int, cfg: ModelConfig) -> nn.Module:
    if cfg.kind == "tcn":
        return TCN(n_features, cfg)
    raise ValueError(f"unknown model kind {cfg.kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
