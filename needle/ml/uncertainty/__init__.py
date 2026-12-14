"""Uncertainty of a trained network, as a distribution over its weights.

Turn a method on for an estimator in the config:

.. code-block:: yaml

    estimators:
      ratio:
        expands:
          ensembles:
            num: 10
            uncertainty:
              method: swag
              samples: 20
              options: {start_epoch: 15, rank: 20, lr: 2.0e-4}

Every training of that estimator then runs the method's callback and stores a `WeightPosterior` in
its checkpoint. `needle.load` reads the posteriors back and evaluates `samples` draws per network.

A new method is a `WeightPosterior` and an `UncertaintyCallback` (see `needle.ml.uncertainty.base`)
added to `METHODS` with `register`.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional, Type

from needle.ml.uncertainty.base import (
    CHECKPOINT_KEY,
    UncertaintyCallback,
    WeightPosterior,
    trainable_parameters,
)
from needle.ml.uncertainty.swag import SWAG, SWAGPosterior


class Method(NamedTuple):
    """The two halves of an uncertainty method."""

    callback: Type[UncertaintyCallback]
    posterior: Type[WeightPosterior]


#: The available methods by the name used for ``uncertainty.method`` in the config.
METHODS: Dict[str, Method] = {"swag": Method(SWAG, SWAGPosterior)}


def register(name: str, callback: Type[UncertaintyCallback], posterior: Type[WeightPosterior]) -> None:
    """Make a method available as ``uncertainty.method: <name>``."""
    METHODS[name] = Method(callback, posterior)


def _method(name: str) -> Method:
    if name not in METHODS:
        raise ValueError(f"Unknown uncertainty method {name!r}. Available are: {sorted(METHODS)}")
    return METHODS[name]


def build_callback(uncertainty: Any) -> Optional[UncertaintyCallback]:
    """The training callback for an `UncertaintyConfig` (or an equivalent mapping); None if no method is set."""
    method = uncertainty.get("method") if uncertainty is not None else None
    if not method:
        return None
    return _method(method).callback(**dict(uncertainty.get("options") or {}))


def posterior_from_checkpoint(checkpoint: Dict[str, Any]) -> Optional[WeightPosterior]:
    """The posterior a method stored in a Lightning checkpoint; None if the checkpoint has none."""
    entry = checkpoint.get(CHECKPOINT_KEY)
    if entry is None:
        return None
    return _method(entry["method"]).posterior.from_state_dict(entry["state"])


__all__ = [
    "CHECKPOINT_KEY",
    "METHODS",
    "Method",
    "SWAG",
    "SWAGPosterior",
    "UncertaintyCallback",
    "WeightPosterior",
    "build_callback",
    "posterior_from_checkpoint",
    "register",
    "trainable_parameters",
]
