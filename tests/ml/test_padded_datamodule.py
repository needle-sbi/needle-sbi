from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from needle.ml.lightning.datamodules.padded_datamodule import PaddedDataModule

N_EVENTS = 500
N_FOLDS = 3


@pytest.fixture(params=[N_EVENTS, 200], ids=["one_partition", "three_partitions"])
def dataset_config(request: pytest.FixtureRequest, tmp_path: Path) -> dict:
    """One parquet file read as a single partition, or as three with divisions (0, 200, 400, 500)."""
    path = tmp_path / "events.parquet"
    values = np.arange(N_EVENTS, dtype=np.float32)
    ak.to_parquet(ak.Array({"x": values, "y": values}), path, row_group_size=request.param)
    return {
        "paths": str(path),
        "format": "parquet",
        "features_columns": ["x"],
        "labels_columns": ["y"],
        "dak_reader_kwargs": {"split_row_groups": True},
    }


def _event_ids(loader) -> list[int]:
    return [int(x) for features, _ in loader for x in features.flatten().tolist()]


@pytest.mark.parametrize("multiprocessing_type", ["torch", "dask"])
def test_folds_tile_the_dataset(dataset_config: dict, multiprocessing_type: str) -> None:
    """Every fold, including fold 0, validates exactly its own window of events and trains on
    all the others, whether or not the fold boundaries fall inside a partition.
    """
    fold_size = N_EVENTS // N_FOLDS

    for fold_index in range(N_FOLDS):
        datamodule = PaddedDataModule(
            dataset_config=dataset_config,
            fold_index=fold_index,
            n_folds=N_FOLDS,
            multiprocessing_type=multiprocessing_type,
            shuffle_partitions=False,
            shuffle_events=False,
        )
        datamodule.setup()

        train = _event_ids(datamodule.train_dataloader())
        val = _event_ids(datamodule.val_dataloader())
        fold_end = N_EVENTS if fold_index == N_FOLDS - 1 else (fold_index + 1) * fold_size

        assert sorted(val) == list(range(fold_index * fold_size, fold_end))
        assert sorted(train + val) == list(range(N_EVENTS))
        # The loaders report the size of their split, which Lightning uses to schedule validation.
        assert len(datamodule.train_dataloader().dataset) == len(train)
        assert len(datamodule.val_dataloader().dataset) == len(val)


def test_validation_runs_in_a_kfold_training(dataset_config: dict) -> None:
    """With the full dataset length reported for a k-fold split, an epoch ended before Lightning's
    validation trigger and `val_loss` was never logged.
    """
    import lightning as L
    import torch

    class Regressor(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)

        def _loss(self, batch: tuple) -> torch.Tensor:
            x, y = batch
            return ((self.layer(x.flatten(1)) - y.flatten(1)) ** 2).mean()

        def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
            return self._loss(batch)

        def validation_step(self, batch: tuple, batch_idx: int) -> None:
            self.log("val_loss", self._loss(batch))

        def configure_optimizers(self) -> torch.optim.Optimizer:
            return torch.optim.SGD(self.parameters(), lr=1e-9)

    datamodule = PaddedDataModule(dataset_config=dataset_config, fold_index=1, n_folds=N_FOLDS, batch_size=32)
    trainer = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(Regressor(), datamodule=datamodule)
    assert "val_loss" in trainer.callback_metrics
