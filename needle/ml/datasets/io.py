"""
Multiprocessing-safe data reader
"""

import logging
import multiprocessing as mp

import awkward as ak
import dask
import dask_awkward as dak

from needle.etl.array import are_divisions_valid
from needle.ml.datasets.kfold import EventRange

logger = logging.getLogger("ml")


def _select_event_ranges(partition: ak.Array, event_ranges: list[EventRange]) -> ak.Array:
    slices = [partition[start:stop] for start, stop in event_ranges]
    return slices[0] if len(slices) == 1 else ak.concatenate(slices)


def load_partition(
    array: dak.Array,  # type: ignore
    partition_id: int,
    event_ranges: list[EventRange] | None = None,
) -> dak.Array:  # type: ignore
    """Delayed read of a dask partition

    Args:
        array (dask_awkward.Array): Delayed Array
        partition_id (int): The index of the desired partition
        event_ranges (list[EventRange], Optional): Half-open `(start, stop)` ranges of *local*
            event indices to keep, concatenated in the given order. None returns the whole
            partition. See :attr:`needle.ml.datasets.kfold.KFold.partitions`.

    Returns:
        dask_awkward.Array:
            Delayed partition as a dak.Array. The partition is read once, however many ranges
            are requested.
    """
    logger.debug(f"Loading partition {partition_id}.")
    partition = array.partitions[partition_id]

    if event_ranges is None:
        return partition

    return partition.map_partitions(_select_event_ranges, event_ranges=event_ranges)


class PartitionQueue:
    """
    Class that manages the reading of individual dask partitions in a thread-safe manner.
    This is specially useful for using multi-processing from libraries other than dask,
    such as pytorch's DataLoader. The read Lock ensures that only one thread can read the
    file at a time.
    """

    array: dak.Array  # type: ignore
    total_num_partitions: int

    def __init__(
        self,
        array: dak.Array,  # type: ignore
    ) -> None:
        """Initialize a PartitionQueue instance for the given dask awkward array.

        Args:
            array (dak.Array): Dask Awkward Array to manage partitions.
        """
        dask.config.set(  # type: ignore
            scheduler="single-threaded",
            num_workers=1,
        )

        self.array = array
        self.total_num_partitions = array.npartitions

        if self.total_num_partitions > 1:
            if not are_divisions_valid(self.array.divisions):
                self.array.eager_compute_divisions()
            self.read_lock = mp.Lock()
            self.manager = mp.Manager()

    def load_partition_thread_safe(
        self,
        partition_id: int,
        event_ranges: list[EventRange] | None,
    ) -> dak.Array:
        """Load a partition from the Dask Awkward Array.

        Args:
            partition_id (int): Index of the partition to load.
            event_ranges (list[EventRange], Optional): The *local* event ranges to keep. See
                documentation of :func:`load_partition` for more information.

        Returns:
            ak.Array: The loaded partition as an Awkward Array. Will execute the dask graph
                using the '.compute()' method. Will always return a single partition.
        """
        if self.total_num_partitions == 1:
            return load_partition(self.array, partition_id, event_ranges)

        with self.read_lock:
            return load_partition(self.array, partition_id, event_ranges)
