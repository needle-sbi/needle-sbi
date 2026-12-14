"""The "ratio trick": turning a classifier output into a likelihood ratio.

A classifier trained to separate samples of ``p(x | y=0)`` from samples of ``p(x | y=1)`` estimates
``s(x) = p(x | y=1) / (p(x | y=0) + p(x | y=1))`` when the two samples have the same size, so

    r(x) = p(x | y=1) / p(x | y=0) = s(x) / (1 - s(x)).

Weighting every event of a sample of ``p(x | y=0)`` by ``r(x)`` turns it into a sample of
``p(x | y=1)``: this is importance sampling with a learned weight.
"""

from __future__ import annotations

import torch


def density_ratio(score: torch.Tensor, prior_ratio: float = 1.0, eps: float = 1e-7) -> torch.Tensor:
    """``r(x) = s(x) / (1 - s(x))`` for classifier outputs ``s(x)`` in (0, 1).

    Args:
        score: Classifier output ``s(x)``: the probability that ``x`` belongs to ``y = 1``.
        prior_ratio: ``N_0 / N_1``, the ratio of the training sample sizes. A classifier trained on
            unbalanced classes learns ``N_1 p_1 / (N_0 p_0 + N_1 p_1)``; this factor corrects for it.
        eps: Scores are clamped to ``[eps, 1 - eps]``, which bounds the ratio.
    """
    score = score.clamp(eps, 1 - eps)
    return prior_ratio * score / (1 - score)


def log_density_ratio(score: torch.Tensor, prior_ratio: float = 1.0, eps: float = 1e-7) -> torch.Tensor:
    """``log r(x)``, see `density_ratio`."""
    return torch.log(density_ratio(score, prior_ratio=prior_ratio, eps=eps))


__all__ = [
    "density_ratio",
    "log_density_ratio",
]
