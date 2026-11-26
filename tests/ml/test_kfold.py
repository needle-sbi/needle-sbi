import math
from pathlib import Path

import awkward as ak
import dask_awkward as dak
import numpy as np
import pytest

from needle.etl.array import brute_force_divisions
from needle.ml.datasets.io import PartitionQueue, load_partition
from needle.ml.datasets.kfold import Divisions, KFold, PartitionDict


@pytest.fixture(scope="module")
def array(tmp_path_factory: pytest.TempPathFactory) -> dak.Array:
    data_dir = tmp_path_factory.mktemp("awkward_data")

    partition_lengths = [
        874_000,
        84_000,
        1_428_000,
        1_369_000,
        1_428_000,
        1_428_000,
        1_003_000,
        1_410_000,
        823_000,
        1_260_000,
    ]

    parquet_files = []

    for i, n in enumerate(partition_lengths):
        arr = ak.Array({"x": np.arange(n)})
        fname = Path(data_dir) / f"part_{i:02d}.parquet"
        ak.to_parquet(arr, fname)
        parquet_files.append(fname)

    dak_array = dak.from_parquet(parquet_files)
    assert isinstance(dak_array, dak.Array)
    dak_array.eager_compute_divisions()

    if not any(dak_array.divisions):
        dak_array._divisions = brute_force_divisions(parquet_files)

    return dak_array


@pytest.fixture
def ten_event_array(tmp_path: Path) -> dak.Array:
    from needle.etl.dask_ingestor import Ingestor

    path = tmp_path / "ten_events.parquet"
    arr = ak.Array({"x": np.arange(10, dtype=np.float32)})
    ak.to_parquet(arr, path)
    return Ingestor(str(path)).array


def _global_events(divisions: Divisions, partitions: PartitionDict) -> list[int]:
    """Expand a PartitionDict into the global event indices it selects."""
    events: list[int] = []

    for pid, event_ranges in partitions.items():
        partition_size = divisions[pid + 1] - divisions[pid]

        for start, stop in event_ranges or [(0, partition_size)]:
            assert 0 <= start < stop <= partition_size
            events.extend(range(divisions[pid] + start, divisions[pid] + stop))

    return events


class TestKFold:
    def calculate_array_length(
        self,
        array: dak.Array,
        partition_dict: PartitionDict,
    ) -> int:
        fold_length = 0

        for pid, event_ranges in partition_dict.items():
            sub_array = load_partition(
                array,
                partition_id=pid,
                event_ranges=event_ranges,
            ).compute()
            fold_length += len(sub_array)

        return fold_length

    @pytest.mark.parametrize("n_folds", list(range(3, 10)))
    def test_instantiation(
        self,
        array: dak.Array,
        n_folds: int,
    ):
        length_fold: dict[int, int] = {}
        desired_ratio = 1 - 1 / n_folds
        assert array.divisions[-1]

        for fold in range(n_folds):
            kfold = KFold(
                fold_index=fold,
                n_folds=n_folds,
                divisions=array.divisions,
                is_training=True,
            )
            length_fold[fold] = self.calculate_array_length(
                array,
                partition_dict=kfold.partitions,
            )
            fold_ratio = length_fold[fold] / array.divisions[-1]
            assert math.isclose(desired_ratio, fold_ratio, rel_tol=0.01)

    @pytest.mark.parametrize("n_folds", [2, 3, 5, 7])
    @pytest.mark.parametrize(
        "divisions",
        [
            (0, 900),  # every fold lies inside the only partition
            (0, 600, 900),  # first partition larger than a fold
            (0, 1760, 2000),
            (0, 1000, 2000, 2500),
            (0, 300, 600, 900),  # fold boundaries on partition boundaries
            (0, 7, 8, 150, 151, 400),
        ],
    )
    def test_folds_tile_the_dataset(self, divisions: Divisions, n_folds: int) -> None:
        """Each fold validates exactly its own window of events and trains on all the others."""
        total = divisions[-1]
        fold_size = total // n_folds

        for fold in range(n_folds):
            train = _global_events(divisions, KFold(fold, n_folds, divisions, is_training=True).partitions)
            val = _global_events(divisions, KFold(fold, n_folds, divisions, is_training=False).partitions)
            fold_end = total if fold == n_folds - 1 else (fold + 1) * fold_size

            assert sorted(val) == list(range(fold * fold_size, fold_end))
            assert sorted(train + val) == list(range(total))
            assert KFold(fold, n_folds, divisions, is_training=True).n_events == len(train)
            assert KFold(fold, n_folds, divisions, is_training=False).n_events == len(val)

    def test_n_events_is_the_whole_split_after_masking(self) -> None:
        """A worker masks away the partitions of the other workers; the split size must not change."""
        kfold = KFold(1, 3, (0, 300, 600, 900), is_training=True)
        kfold.mask([True, False])
        assert kfold.n_events == 600

    def test_shuffle_keeps_the_ranges_of_each_partition(self) -> None:
        kfold = KFold(fold_index=1, n_folds=3, divisions=(0, 400, 500, 900, 1200), is_training=True)
        before = dict(kfold.partitions)
        assert before == {0: None, 2: [(300, 400)], 3: None}

        kfold.shuffle(np.random.default_rng(0))

        assert kfold.partitions == before


class TestLoadPartitionRanges:
    """`load_partition` must return exactly the requested local event ranges, keeping the record
    type even when a single event is selected (a typeless empty array used to crash any
    downstream field access).
    """

    @pytest.mark.parametrize("remaining", [5, 2, 1])
    def test_tail_range_keeps_correct_remaining_events(
        self,
        ten_event_array: dak.Array,
        remaining: int,
    ) -> None:
        sliced = load_partition(
            ten_event_array,
            partition_id=0,
            event_ranges=[(10 - remaining, 10)],
        ).compute()

        assert len(sliced) == remaining
        assert list(sliced.fields) == ["x"]
        assert sliced["x"].to_list() == list(range(10 - remaining, 10))

    def test_head_and_tail_ranges_are_concatenated(self, ten_event_array: dak.Array) -> None:
        sliced = load_partition(ten_event_array, partition_id=0, event_ranges=[(0, 3), (8, 10)]).compute()

        assert list(sliced.fields) == ["x"]
        assert sliced["x"].to_list() == [0, 1, 2, 8, 9]

    def test_partition_queue_slices_a_single_partition(self, ten_event_array: dak.Array) -> None:
        """A one-partition queue used to return the whole array, ignoring the requested events."""
        queue = PartitionQueue(ten_event_array)

        sliced = queue.load_partition_thread_safe(0, [(2, 5)]).compute()

        assert sliced["x"].to_list() == [2, 3, 4]


class TestPartitionQueuePreservesDivisions:
    """Regression test: PartitionQueue must not silently re-corrupt already-valid divisions.

    `PartitionQueue.__init__` unconditionally called `array.eager_compute_divisions()` again
    whenever `npartitions > 1`, even if the array's divisions had already been correctly
    computed upstream. Re-running dask_awkward's own `eager_compute_divisions()` can
    re-corrupt an already-valid divisions tuple (collapsing interior/trailing boundaries back
    to zero for certain array shapes), which then makes downstream partition slicing (via
    `load_partition`) silently return an empty, typeless `EmptyArray` instead of the real data.

    Uses a multi-file array (like the `array` fixture above) to obtain reliably correct,
    already-valid divisions independent of any single-file/row-group-split repair logic.
    """

    def test_kfold_partitions_are_non_empty_after_partition_queue_construction(
        self,
        array: dak.Array,
    ) -> None:
        assert array.divisions[0] == 0
        assert all(b > a for a, b in zip(array.divisions, array.divisions[1:]))

        # PartitionQueue construction must not alter already-valid divisions.
        divisions_before = array.divisions
        queue = PartitionQueue(array)
        assert queue.array.divisions == divisions_before

        kfold = KFold(fold_index=0, n_folds=3, divisions=array.divisions, is_training=False)

        total = 0
        for pid, event_ranges in kfold.partitions.items():
            sub_array = queue.load_partition_thread_safe(pid, event_ranges).compute()
            assert len(sub_array) > 0, f"partition {pid} (ranges={event_ranges}) was unexpectedly empty"
            total += len(sub_array)

        assert math.isclose(total, array.divisions[-1] / 3, rel_tol=0.01)
