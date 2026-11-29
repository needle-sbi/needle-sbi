"""Tests for the uncertainty interface and its SWAG implementation."""

from __future__ import annotations

from typing import Any, Dict

import lightning as L
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from needle.ml.uncertainty import (
    CHECKPOINT_KEY,
    METHODS,
    SWAG,
    SWAGPosterior,
    build_callback,
    posterior_from_checkpoint,
)


def _snapshots(n: int = 200, seed: int = 0) -> torch.Tensor:
    """Correlated two-dimensional "weights": the second follows the first."""
    generator = torch.Generator().manual_seed(seed)
    first = torch.randn(n, generator=generator)
    return torch.stack([1.0 + first, -2.0 + 0.5 * first + 0.1 * torch.randn(n, generator=generator)], dim=1)


class TestSWAGPosterior:
    def test_moments_match_the_snapshots(self) -> None:
        snapshots = _snapshots()
        posterior = SWAGPosterior(rank=5)
        for snapshot in snapshots:
            posterior.update({"w": snapshot})

        assert posterior.n_snapshots == len(snapshots)
        assert torch.allclose(posterior.mean()["w"], snapshots.mean(0), atol=1e-5)
        assert torch.allclose(posterior.variance()["w"].float(), snapshots.var(0, unbiased=False), atol=1e-4)
        assert len(posterior._deviations["w"]) == 5  # only the last `rank` deviations are kept

    def test_samples_follow_the_gaussian(self) -> None:
        snapshots = _snapshots()
        posterior = SWAGPosterior(rank=0)  # diagonal only: the sample variance is `scale` times the variance
        for snapshot in snapshots:
            posterior.update({"w": snapshot})

        generator = torch.Generator().manual_seed(1)
        draws = torch.stack([posterior.sample(generator, scale=1.0)["w"] for _ in range(4000)])
        assert torch.allclose(draws.mean(0), posterior.mean()["w"], atol=0.05)
        assert torch.allclose(draws.var(0), posterior.variance()["w"].float(), rtol=0.1)
        half = torch.stack([posterior.sample(generator, scale=0.5)["w"] for _ in range(4000)])
        assert torch.allclose(half.var(0), 0.5 * posterior.variance()["w"].float(), rtol=0.1)

    def test_low_rank_part_carries_the_correlation(self) -> None:
        snapshots = _snapshots()
        diagonal, low_rank = SWAGPosterior(rank=0), SWAGPosterior(rank=50)
        for snapshot in snapshots:
            diagonal.update({"w": snapshot})
            low_rank.update({"w": snapshot})

        def correlation(posterior: SWAGPosterior) -> float:
            generator = torch.Generator().manual_seed(2)
            draws = torch.stack([posterior.sample(generator)["w"] for _ in range(4000)])
            return float(torch.corrcoef(draws.T)[0, 1])

        assert abs(correlation(diagonal)) < 0.1
        assert correlation(low_rank) > 0.3

    def test_sampling_is_reproducible_and_scale_zero_is_the_mean(self) -> None:
        posterior = SWAGPosterior(rank=3)
        for snapshot in _snapshots(10):
            posterior.update({"w": snapshot})

        first = posterior.sample(torch.Generator().manual_seed(7))["w"]
        assert torch.equal(first, posterior.sample(torch.Generator().manual_seed(7))["w"])
        assert not torch.equal(first, posterior.sample(torch.Generator().manual_seed(8))["w"])
        assert torch.equal(posterior.sample(scale=0.0)["w"], posterior.mean()["w"])

    def test_state_dict_round_trip_and_subset(self) -> None:
        posterior = SWAGPosterior(rank=3)
        for snapshot in _snapshots(10):
            posterior.update({"model.w": snapshot, "loss.scale": snapshot[:1]})

        restored = SWAGPosterior.from_state_dict(posterior.state_dict())
        generator = [torch.Generator().manual_seed(3) for _ in range(2)]
        assert torch.equal(restored.sample(generator[0])["model.w"], posterior.sample(generator[1])["model.w"])

        subset = posterior.subset("model")
        assert subset.names() == ["w"] and torch.equal(subset.mean()["w"], posterior.mean()["model.w"])

    def test_invalid_use_raises(self) -> None:
        with pytest.raises(ValueError, match="rank"):
            SWAGPosterior(rank=-1)
        with pytest.raises(ValueError, match="no snapshot"):
            SWAGPosterior().sample()
        posterior = SWAGPosterior()
        posterior.update({"w": torch.zeros(2)})
        with pytest.raises(ValueError, match="changed"):
            posterior.update({"v": torch.zeros(2)})

    def test_records_only_trainable_parameters_of_a_module(self) -> None:
        module = nn.Linear(2, 1)
        module.bias.requires_grad_(False)
        posterior = SWAGPosterior()
        posterior.update(module)
        assert posterior.names() == ["weight"]


class _Regression(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Linear(2, 1)
        self.learning_rates: list[float] = []

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = batch
        return nn.functional.mse_loss(self.model(x), y)

    def on_train_epoch_start(self) -> None:  # called after the callbacks' hook of the same name
        self.learning_rates.append(self.trainer.optimizers[0].param_groups[0]["lr"])

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        return {"optimizer": optimizer, "lr_scheduler": torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)}


def _fit(callback: SWAG, tmp_path: Any, max_epochs: int = 8) -> tuple[_Regression, Dict[str, Any]]:
    torch.manual_seed(0)
    x = torch.randn(256, 2)
    y = x @ torch.tensor([[1.0], [-1.0]]) + 0.3 * torch.randn(256, 1)
    module = _Regression()
    trainer = L.Trainer(
        max_epochs=max_epochs,
        callbacks=[callback],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        accelerator="cpu",
    )
    trainer.fit(module, DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True))
    trainer.save_checkpoint(tmp_path / "model.ckpt")
    return module, torch.load(tmp_path / "model.ckpt", weights_only=False)


class TestSWAGCallback:
    def test_collects_from_start_epoch_and_stores_the_posterior(self, tmp_path: Any) -> None:
        _, checkpoint = _fit(SWAG(start_epoch=5, rank=2), tmp_path)

        assert checkpoint[CHECKPOINT_KEY]["method"] == "swag"
        posterior = posterior_from_checkpoint(checkpoint)
        assert isinstance(posterior, SWAGPosterior)
        assert posterior.n_snapshots == 3  # epochs 5, 6 and 7
        assert set(posterior.names()) == {"model.weight", "model.bias"}
        assert all(bool((v > 0).all()) for v in posterior.variance().values())  # SGD kept moving

    def test_fractional_start_epoch(self, tmp_path: Any) -> None:
        _, checkpoint = _fit(SWAG(start_epoch=0.75), tmp_path)
        assert posterior_from_checkpoint(checkpoint).n_snapshots == 2  # type: ignore[union-attr]

    def test_learning_rate_is_held_from_start_epoch(self, tmp_path: Any) -> None:
        module, _ = _fit(SWAG(start_epoch=4, lr=0.02), tmp_path)
        assert module.learning_rates[:4] == pytest.approx([0.1, 0.05, 0.025, 0.0125])  # the model's scheduler
        assert module.learning_rates[4:] == pytest.approx([0.02] * 4)

    def test_without_lr_the_scheduler_is_untouched(self, tmp_path: Any) -> None:
        module, _ = _fit(SWAG(start_epoch=4), tmp_path)
        assert module.learning_rates[-1] == pytest.approx(0.1 * 0.5**7)

    def test_invalid_arguments_raise(self) -> None:
        with pytest.raises(ValueError, match="start_epoch"):
            SWAG(start_epoch=1.5)
        with pytest.raises(ValueError, match="lr"):
            SWAG(lr=0.0)


class TestRegistry:
    def test_build_callback(self) -> None:
        assert build_callback(None) is None
        assert build_callback({"method": None}) is None
        callback = build_callback({"method": "swag", "options": {"rank": 7, "start_epoch": 3}})
        assert isinstance(callback, SWAG) and callback.rank == 7 and callback.start_epoch == 3
        with pytest.raises(ValueError, match="Unknown uncertainty method"):
            build_callback({"method": "nonsense"})

    def test_checkpoint_without_a_posterior(self) -> None:
        assert posterior_from_checkpoint({"state_dict": {}}) is None
        assert "swag" in METHODS
