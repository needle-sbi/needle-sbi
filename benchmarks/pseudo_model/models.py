"""Models used only for benchmarking inference: their weights are random, never trained."""

from __future__ import annotations

from typing import Any, List

import lightning as L
import torch
import torch.nn as nn


class MLP(nn.Module):
    """``Linear(num_features, h) -> n_hidden x Linear(h, h) -> Linear(h, 1)`` with ReLU in between."""

    def __init__(self, num_features: int, hidden_dim: int, n_hidden: int) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(num_features, hidden_dim), nn.ReLU()]
        for _ in range(n_hidden):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def n_parameters(num_features: int, hidden_dim: int, n_hidden: int) -> int:
    """Parameter count of `MLP`."""
    return (num_features + 1) * hidden_dim + n_hidden * (hidden_dim * hidden_dim + hidden_dim) + hidden_dim + 1


class MLPModule(L.LightningModule):
    """Lightning wrapper so the benchmark runs are loaded exactly like trained ones."""

    def __init__(self, num_features: int, hidden_dim: int, n_hidden: int, dataset_config: Any = None) -> None:
        super().__init__()
        self.model = MLP(num_features, hidden_dim, n_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
