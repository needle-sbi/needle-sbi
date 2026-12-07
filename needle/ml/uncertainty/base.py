"""The interface every uncertainty method implements.

An uncertainty method has two halves, which meet in the checkpoint:

- During training, a `lightning.Callback` (a subclass of `UncertaintyCallback`) observes the network
  and builds a `WeightPosterior`: a distribution over the network's parameters. The callback writes
  it into the Lightning checkpoint under `CHECKPOINT_KEY`.
- At evaluation, the posterior is read back (`needle.ml.uncertainty.posterior_from_checkpoint`) and
  sampled. Each sample is a complete set of parameters, i.e. one more network with the architecture
  of the trained one, so anything that can evaluate the network can evaluate the samples.

Neither half knows what the network computes. A method written against this interface therefore
applies to any neural surrogate (a classifier, a normalising flow, a diffusion model, ...).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import lightning as L
import torch
import torch.nn as nn

#: Top-level key of a Lightning checkpoint under which a method stores its posterior.
CHECKPOINT_KEY = "uncertainty"


class WeightPosterior(ABC):
    """A distribution over the parameters of one network.

    Parameters are addressed by name, as in `torch.nn.Module.named_parameters`.
    """

    #: Name of the method in the registry (`needle.ml.uncertainty.METHODS`) and in checkpoints.
    method: str = ""

    @abstractmethod
    def mean(self) -> Dict[str, torch.Tensor]:
        """The central parameters ``{name: tensor}``."""

    @abstractmethod
    def sample(self, generator: Optional[torch.Generator] = None, scale: float = 1.0) -> Dict[str, torch.Tensor]:
        """One draw ``{name: tensor}`` of the parameters.

        Args:
            generator: Source of randomness (on the CPU). Pass a seeded generator for reproducible draws.
            scale: Multiplies the covariance of the distribution. 0 returns the mean.
        """

    @abstractmethod
    def state_dict(self) -> Dict[str, Any]:
        """Everything needed to rebuild the posterior with `from_state_dict`, as plain tensors and numbers."""

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> WeightPosterior:
        """Rebuild a posterior from `state_dict`."""

    @abstractmethod
    def subset(self, prefix: str) -> WeightPosterior:
        """The posterior of the sub-module called `prefix`, with the prefix removed from the names.

        Training observes a `LightningModule`, evaluation uses the `nn.Module` it wraps (usually its
        ``model`` attribute); this maps the names of the former onto the latter.
        """

    def names(self) -> list[str]:
        """The names of the parameters the posterior covers."""
        return list(self.mean())


class UncertaintyCallback(L.Callback, ABC):
    """A training callback that builds a `WeightPosterior` and stores it in every checkpoint."""

    @property
    @abstractmethod
    def posterior(self) -> Optional[WeightPosterior]:
        """The posterior collected so far, or None before the first observation."""

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: Dict[str, Any]) -> None:
        posterior = self.posterior
        if posterior is not None:
            checkpoint[CHECKPOINT_KEY] = {"method": posterior.method, "state": posterior.state_dict()}


def trainable_parameters(module: nn.Module) -> Dict[str, torch.Tensor]:
    """The parameters of `module` that training changes, ``{name: tensor}``."""
    return {name: parameter for name, parameter in module.named_parameters() if parameter.requires_grad}


__all__ = [
    "CHECKPOINT_KEY",
    "UncertaintyCallback",
    "WeightPosterior",
    "trainable_parameters",
]
