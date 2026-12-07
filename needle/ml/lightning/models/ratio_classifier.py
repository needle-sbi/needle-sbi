"""A neural likelihood-ratio estimator: a classifier trained to separate two hypotheses.

A classifier trained with binary cross-entropy on balanced samples of ``p(x | y=0)`` and
``p(x | y=1)`` converges to ``s(x) = p(x | y=1) / (p(x | y=0) + p(x | y=1))``. The likelihood ratio
follows from the "ratio trick", ``r(x) = p(x | y=1) / p(x | y=0) = s(x) / (1 - s(x))``; see
`needle.api.ratio.density_ratio`.
"""

from __future__ import annotations

from typing import Any, List

import lightning as L
import torch
import torch.nn as nn

from needle.utils.config_schema import DatasetConfig


class RatioClassifier(nn.Module):
    """A fully connected classifier returning the probability ``s(x)`` that ``x`` is from ``y = 1``.

    The inputs are standardised with a mean and a standard deviation that are measured once on
    training data (`fit_standardisation`) and stored as buffers, so a checkpoint carries
    everything needed to evaluate the network on raw inputs.

    Args:
        num_features: Number of input features per event.
        hidden_dim: Width of the hidden layers.
        n_hidden: Number of hidden layers.
    """

    mean: torch.Tensor
    std: torch.Tensor
    fitted: torch.Tensor

    def __init__(self, num_features: int, hidden_dim: int = 64, n_hidden: int = 3) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("std", torch.ones(num_features))
        self.register_buffer("fitted", torch.tensor(False))

        layers: List[nn.Module] = []
        width = num_features
        for _ in range(n_hidden):
            layers += [nn.Linear(width, hidden_dim), nn.SiLU()]
            width = hidden_dim
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    @torch.no_grad()
    def fit_standardisation(self, x: torch.Tensor) -> None:
        """Set the input mean and standard deviation from a batch of training inputs."""
        x = x.flatten(1)
        self.mean.copy_(x.mean(dim=0))
        self.std.copy_(x.std(dim=0).clamp_min(1e-6))
        self.fitted.fill_(True)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """The classifier output before the sigmoid, shape ``[batch, 1]``; equals ``log r(x)``."""
        return self.net((x.flatten(1) - self.mean) / self.std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``s(x)`` in (0, 1), shape ``[batch, 1]``. `x` is ``[batch, features]`` or any shape that
        flattens to it, such as the ``[batch, 1, features]`` batches of `PaddedDataModule`.
        """
        return torch.sigmoid(self.logits(x))


class RatioClassifierModule(L.LightningModule):
    """Trains a `RatioClassifier` with binary cross-entropy.

    The number of input features is the number of ``features_columns`` of the dataset. The label
    column must hold 0 for events of the reference hypothesis and 1 for the other one, and the two
    classes should be balanced (otherwise scale the ratio by ``N_0 / N_1``).

    Args:
        dataset_config: The estimator's dataset config (passed in by the training task).
        hidden_dim: Width of the hidden layers.
        n_hidden: Number of hidden layers.
        lr: Initial Adam learning rate.
        weight_decay: Adam weight decay.
        lr_decay: Factor the learning rate is multiplied by after every epoch (1 keeps it constant).
    """

    def __init__(
        self,
        dataset_config: Any,
        hidden_dim: int = 64,
        n_hidden: int = 3,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lr_decay: float = 1.0,
    ) -> None:
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay
        self.lr_decay = lr_decay
        num_features = len(DatasetConfig(**dataset_config).features_columns or [])
        self.model = RatioClassifier(num_features, hidden_dim=hidden_dim, n_hidden=n_hidden)
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _loss(self, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        x, y = batch
        return self.loss(self.model.logits(x), y.reshape(-1, 1).float())

    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
        if not bool(self.model.fitted):
            self.model.fit_standardisation(batch[0])

        loss = self._loss(batch)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        self.log("val_loss", self._loss(batch))

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.lr_decay)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
