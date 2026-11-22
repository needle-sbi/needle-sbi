from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from needle.ml.lightning.datamodules.padded_datamodule import PaddedDataModule

N_EVENTS = 500
N_FOLDS = 2


@pytest.fixture
def dataset_config(tmp_path: Path) -> dict:
    """One parquet file read as three partitions with divisions (0, 200, 400, 500)."""
    path = tmp_path / "events.parquet"
    values = np.arange(N_EVENTS, dtype=np.float32)
    ak.to_parquet(ak.Array({"x": values, "y": values}), path, row_group_size=200)
    return {
        "paths": str(path),
        "format": "parquet",
        "features_columns": ["x"],
        "labels_columns": ["y"],
        "dak_reader_kwargs": {"split_row_groups": True},
    }


def _event_ids(loader) -> list[int]:
    return [int(x) for features, _ in loader for x in features.flatten().tolist()]


@pytest.mark.parametrize("fold_index", range(N_FOLDS))
def test_every_fold_gets_a_train_validation_split(dataset_config: dict, fold_index: int) -> None:
    """Fold 0 used to skip k-fold splitting (`if self.fold_index` is falsy for 0), so it trained
    and validated on the full dataset.
    """
    datamodule = PaddedDataModule(
        dataset_config=dataset_config,
        fold_index=fold_index,
        n_folds=N_FOLDS,
        shuffle_partitions=False,
        shuffle_events=False,
    )
    datamodule.setup()

    train = _event_ids(datamodule.train_dataloader())
    val = _event_ids(datamodule.val_dataloader())

    assert len(train) == len(val) == N_EVENTS // N_FOLDS
    assert sorted(train + val) == list(range(N_EVENTS))
