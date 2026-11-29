r"""SWAG: a Gaussian over the weights of a network, fitted to the path of the optimiser.

Stochastic Weight Averaging-Gaussian (Maddox et al., "A Simple Baseline for Bayesian Uncertainty in
Deep Learning", NeurIPS 2019). Towards the end of training, with the learning rate held constant,
the optimiser no longer converges but moves around a solution. SWAG records the weights
:math:`\theta_i` once per epoch during that phase and keeps three statistics of them:

- the running mean :math:`\bar\theta`,
- the running mean of squares, which gives a variance per weight
  :math:`\Sigma_\mathrm{diag} = \overline{\theta^2} - \bar\theta^2`,
- the last :math:`K` deviations :math:`D = [\theta_i - \bar\theta_i]`, a low-rank estimate of how
  the weights move together.

The weights are then taken to follow
:math:`\mathcal{N}\big(\bar\theta,\; s\,(\Sigma_\mathrm{diag} + D D^\top / (K - 1))\big)`
with a scale :math:`s` (0.5 in the paper), and a sample is

.. math::

    \theta = \bar\theta + \sqrt{s}\,\Big(\Sigma_\mathrm{diag}^{1/2} z_1 + \tfrac{1}{\sqrt{K-1}}\,D z_2\Big),
    \qquad z_1 \sim \mathcal{N}(0, I_d),\; z_2 \sim \mathcal{N}(0, I_K).

`SWAGPosterior` holds the statistics and draws samples; `SWAG` is the training callback.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import lightning as L
import torch
import torch.nn as nn

from needle.ml.uncertainty.base import (
    UncertaintyCallback,
    WeightPosterior,
    trainable_parameters,
)
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("swag")


class SWAGPosterior(WeightPosterior):
    """The SWAG statistics of one network.

    Args:
        rank: Number :math:`K` of most recent deviations kept for the low-rank covariance. 0 keeps
            only the variance per weight ("SWAG-diagonal").

    Examples:
        >>> posterior = SWAGPosterior(rank=20)
        >>> for _ in range(epochs):
        ...     train_one_epoch(network)
        ...     posterior.update(network)
        >>> weights = posterior.sample(scale=0.5)             # {name: tensor}
        >>> torch.func.functional_call(network, weights, (x,))
    """

    method = "swag"

    def __init__(self, rank: int = 20) -> None:
        if rank < 0:
            raise ValueError(f"`rank` must not be negative, got {rank}")

        self.rank = rank
        self.n_snapshots = 0
        self._mean: Dict[str, torch.Tensor] = {}
        self._sq_mean: Dict[str, torch.Tensor] = {}
        self._deviations: Dict[str, List[torch.Tensor]] = {}
        self._dtypes: Dict[str, torch.dtype] = {}

    @torch.no_grad()
    def update(self, module: Union[nn.Module, Dict[str, torch.Tensor]]) -> None:
        """Record the current weights of `module` (or a ``{name: tensor}`` mapping) as one more snapshot."""
        weights = trainable_parameters(module) if isinstance(module, nn.Module) else module
        n = self.n_snapshots

        if n > 0 and set(weights) != set(self._mean):
            raise ValueError("The parameters of the network changed between two SWAG snapshots")

        for name, weight in weights.items():
            # The moments are accumulated in double precision: the variance is the small difference
            # of two nearly equal numbers, which single precision does not resolve.
            weight = weight.detach().to("cpu", torch.float64, copy=True)
            if n == 0:
                self._dtypes[name] = weights[name].dtype
                self._mean[name] = weight.clone()
                self._sq_mean[name] = weight.square()
                self._deviations[name] = []
            else:
                self._mean[name].mul_(n / (n + 1)).add_(weight, alpha=1 / (n + 1))
                self._sq_mean[name].mul_(n / (n + 1)).add_(weight.square(), alpha=1 / (n + 1))

            if self.rank > 0:
                self._deviations[name].append((weight - self._mean[name]).to(self._dtypes[name]))
                del self._deviations[name][: -self.rank]

        self.n_snapshots = n + 1

    def mean(self) -> Dict[str, torch.Tensor]:
        return {name: mean.to(self._dtypes[name]) for name, mean in self._mean.items()}

    def variance(self) -> Dict[str, torch.Tensor]:
        r"""The variance per weight, :math:`\overline{\theta^2} - \bar\theta^2` (not below zero)."""
        return {name: (self._sq_mean[name] - mean.square()).clamp_min(0.0) for name, mean in self._mean.items()}

    def sample(self, generator: Optional[torch.Generator] = None, scale: float = 0.5) -> Dict[str, torch.Tensor]:
        """One draw of the weights; see the module docstring for the formula.

        With fewer than two snapshots there is no spread to sample, and the mean is returned.
        """
        if self.n_snapshots == 0:
            raise ValueError("The SWAG posterior holds no snapshot to sample from")
        if scale < 0:
            raise ValueError(f"`scale` must not be negative, got {scale}")
        if self.n_snapshots < 2 or scale == 0:
            return self.mean()

        variance = self.variance()
        n_deviations = len(next(iter(self._deviations.values()), []))
        # One vector z_2 for the whole network: the deviations are columns of a single matrix D.
        z2 = torch.randn(n_deviations, generator=generator) if n_deviations > 1 else None

        sample: Dict[str, torch.Tensor] = {}
        for name, mean in self._mean.items():
            noise = variance[name].sqrt() * torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
            if z2 is not None:
                deviations = torch.stack(self._deviations[name], dim=-1).to(mean.dtype)
                noise = noise + (deviations @ z2.to(mean.dtype)) / (n_deviations - 1) ** 0.5
            sample[name] = (mean + scale**0.5 * noise).to(self._dtypes[name])

        return sample

    def state_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "n_snapshots": self.n_snapshots,
            "dtypes": dict(self._dtypes),
            "mean": dict(self._mean),
            "sq_mean": dict(self._sq_mean),
            "deviations": {
                name: torch.stack(columns) if columns else torch.empty(0) for name, columns in self._deviations.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> SWAGPosterior:
        posterior = cls(rank=int(state["rank"]))
        posterior.n_snapshots = int(state["n_snapshots"])
        posterior._mean = {name: tensor.cpu() for name, tensor in state["mean"].items()}
        posterior._sq_mean = {name: tensor.cpu() for name, tensor in state["sq_mean"].items()}
        posterior._deviations = {name: list(tensor.cpu()) for name, tensor in state["deviations"].items()}
        posterior._dtypes = dict(state["dtypes"])
        return posterior

    def subset(self, prefix: str) -> SWAGPosterior:
        start = prefix if prefix.endswith(".") or not prefix else prefix + "."
        posterior = SWAGPosterior(rank=self.rank)
        posterior.n_snapshots = self.n_snapshots
        posterior._mean = {n[len(start) :]: t for n, t in self._mean.items() if n.startswith(start)}
        posterior._sq_mean = {n[len(start) :]: t for n, t in self._sq_mean.items() if n.startswith(start)}
        posterior._deviations = {n[len(start) :]: t for n, t in self._deviations.items() if n.startswith(start)}
        posterior._dtypes = {n[len(start) :]: t for n, t in self._dtypes.items() if n.startswith(start)}
        return posterior


class SWAG(UncertaintyCallback):
    """Collects a `SWAGPosterior` during training and stores it in the checkpoint.

    Snapshots are taken at the end of every epoch from `start_epoch` on. From that epoch the
    learning rate of every optimiser is held at `lr`, whatever the scheduler of the model does:
    SWAG needs the optimiser to keep moving, which a decayed learning rate prevents.

    Args:
        start_epoch: First epoch (counted from 0) whose weights are recorded. A float in (0, 1) is
            a fraction of ``trainer.max_epochs``. The epochs before it are ordinary training.
        rank: Number of deviations kept for the low-rank covariance, see `SWAGPosterior`.
        lr: Learning rate held from `start_epoch` on. None keeps whatever the scheduler sets.

    Note:
        A network with batch normalisation needs its running statistics recomputed for every
        sampled set of weights. This callback does not do that.
    """

    def __init__(self, start_epoch: Union[int, float] = 0.75, rank: int = 20, lr: Optional[float] = None) -> None:
        if isinstance(start_epoch, float) and not 0 < start_epoch < 1:
            raise ValueError(f"A fractional `start_epoch` must lie in (0, 1), got {start_epoch}")
        if lr is not None and lr <= 0:
            raise ValueError(f"`lr` must be positive, got {lr}")

        self.start_epoch = start_epoch
        self.rank = rank
        self.lr = lr
        self._posterior = SWAGPosterior(rank=rank)

    @property
    def posterior(self) -> Optional[SWAGPosterior]:
        return self._posterior if self._posterior.n_snapshots > 0 else None

    def first_epoch(self, trainer: L.Trainer) -> int:
        """The first recorded epoch, resolved against the length of the training."""
        if isinstance(self.start_epoch, int):
            return self.start_epoch
        if trainer.max_epochs is None or trainer.max_epochs < 1:
            raise ValueError("A fractional `start_epoch` needs the trainer to have `max_epochs`")
        return int(self.start_epoch * trainer.max_epochs)

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        first = self.first_epoch(trainer)
        if trainer.max_epochs is not None and 0 < trainer.max_epochs <= first + 1:
            logger.warning(
                f"SWAG starts at epoch {first} of {trainer.max_epochs}: it will record fewer than two "
                "snapshots and have no spread to sample."
            )

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.lr is not None and trainer.current_epoch >= self.first_epoch(trainer):
            for optimizer in trainer.optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = self.lr

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.current_epoch >= self.first_epoch(trainer):
            self._posterior.update(pl_module)

    def state_dict(self) -> Dict[str, Any]:
        return self._posterior.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self._posterior = SWAGPosterior.from_state_dict(state_dict)


__all__ = [
    "SWAG",
    "SWAGPosterior",
]
