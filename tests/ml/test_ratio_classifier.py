"""Tests for the likelihood-ratio classifier and the ratio trick."""

from __future__ import annotations

import math

import torch

from needle.api.pseudo_model import _fingerprint, _Group
from needle.api.ratio import density_ratio, log_density_ratio
from needle.ml.lightning.models.ratio_classifier import (
    RatioClassifier,
    RatioClassifierModule,
)

DATASET = {"paths": "", "features_columns": ["a", "b"], "labels_columns": ["label"]}


def test_ratio_trick() -> None:
    score = torch.tensor([0.5, 0.75, 0.2])
    assert torch.allclose(density_ratio(score), torch.tensor([1.0, 3.0, 0.25]))
    assert torch.allclose(density_ratio(score, prior_ratio=2.0), torch.tensor([2.0, 6.0, 0.5]))
    assert torch.allclose(log_density_ratio(score), torch.log(torch.tensor([1.0, 3.0, 0.25])))
    assert torch.isfinite(density_ratio(torch.tensor([0.0, 1.0]))).all()  # clamped, never 0 or inf


def test_classifier_output_and_standardisation() -> None:
    model = RatioClassifier(num_features=3, hidden_dim=8, n_hidden=2)
    x = torch.randn(64, 1, 3) * 5 + 2  # the [batch, 1, features] layout of PaddedDataModule
    model.fit_standardisation(x)
    assert bool(model.fitted)
    assert torch.allclose(model.mean, x.flatten(1).mean(0)) and torch.allclose(model.std, x.flatten(1).std(0))
    score = model(x)
    assert score.shape == (64, 1) and bool(((score > 0) & (score < 1)).all())
    assert torch.allclose(model(x.flatten(1)), score)  # flat inputs give the same result
    assert torch.allclose(torch.log(density_ratio(score)), model.logits(x), atol=1e-4)  # logit = log r

    restored = RatioClassifier(num_features=3, hidden_dim=8, n_hidden=2)
    restored.load_state_dict(model.state_dict())  # the standardisation travels with the checkpoint
    assert torch.allclose(restored(x), score)


def test_members_with_their_own_standardisation_vectorise() -> None:
    models = []
    for i in range(3):
        model = RatioClassifier(num_features=2, hidden_dim=8, n_hidden=1).eval()
        model.fit_standardisation(torch.randn(32, 2) + i)
        models.append(model)
    assert len({_fingerprint(model) for model in models}) == 1
    x = torch.randn(16, 2)
    expected = torch.stack([model(x) for model in models])
    assert torch.allclose(_Group(list("abc"), models, "vectorized", None)(x), expected, atol=1e-6)


def test_training_learns_a_known_ratio() -> None:
    """Two unit Gaussians shifted by `delta` have log r(x) = delta * x - delta^2 / 2."""
    torch.manual_seed(0)
    delta, n = 1.0, 4000
    x = torch.cat([torch.randn(n, 1), torch.randn(n, 1) + delta])
    y = torch.cat([torch.zeros(n, 1), torch.ones(n, 1)])
    module = RatioClassifierModule({**DATASET, "features_columns": ["x"]}, hidden_dim=16, n_hidden=2, lr=1e-2)
    module.log = lambda *args, **kwargs: None  # type: ignore[method-assign]  # no trainer attached
    optimizer = module.configure_optimizers()["optimizer"]

    for step in range(300):
        index = torch.randint(0, 2 * n, (512,))
        optimizer.zero_grad()
        module.training_step((x[index].unsqueeze(1), y[index].unsqueeze(1)), step).backward()
        optimizer.step()

    grid = torch.linspace(-1.0, 2.0, 7).unsqueeze(1)
    learned = log_density_ratio(module(grid).detach())
    assert torch.allclose(learned, delta * grid - delta**2 / 2, atol=0.25)
    assert math.isclose(float(module.model.mean), float(x[:512].mean()), abs_tol=1.0)
