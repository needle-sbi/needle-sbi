"""Cross-writer-backend regression tests for the three-body-decay dataset.

These tests exercise `Ingestor` (and, transitively, the divisions brute-force fallbacks in
`needle.etl.array`) against parquet files produced by several different writer libraries, all
from the same underlying three-body-decay numpy array:

    pyarrow.parquet (Table.from_arrays / write_table), pyarrow.dataset.write_dataset,
    pandas (engine="pyarrow"), pandas (engine="fastparquet"), fastparquet (native API),
    dask.dataframe, dask-awkward, polars, Ray Data.

The parquet files themselves are generated *outside* this repo (in a separate, standalone
astral-uv-managed project -- see partitioning_investigation.md / partitioning_investigation_plan.md
for context) and handed over on disk. Point the `THREE_BODY_DATA_ROOT` environment variable at a
directory containing one subfolder per backend, e.g.:

    THREE_BODY_DATA_ROOT/
        pyarrow_table/
        pyarrow_dataset/
        pandas_pyarrow/
        pandas_fastparquet/
        fastparquet/
        dask_dataframe/
        dask_awkward/
        polars/
        ray_data/

Each subfolder may contain a single parquet file or several (e.g. dask.dataframe/Ray typically
write one file per partition). Tests are parametrized dynamically over whichever subfolders are
actually present, so this suite degrades gracefully while backends are added incrementally.

Needle-sbi only *reads* these files (via pyarrow/dask_awkward, both already dependencies) -- no
writer-specific package (fastparquet, polars, ray) needs to be installed here.

Note:
    `Ingestor` currently refuses `split_row_groups=True` combined with more than one resolved
    input file (see `needle.etl.dask_ingestor.Ingestor.__init__`), because the installed
    dask_awkward version silently drops all but the first file's rows in that combination. So
    for any backend directory containing multiple parquet files, this suite asserts that
    combination *raises* rather than attempting to treat it as a working case.
"""

import os
from pathlib import Path

import pytest

from needle.etl.array import are_divisions_valid, brute_force_length
from needle.etl.dask_ingestor import Ingestor
from needle.ml.datasets.io import PartitionQueue
from needle.ml.datasets.kfold import KFold


def _discover_backend_dirs(root: str) -> list[Path]:
    root_path = Path(root)

    if not root_path.is_dir():
        return []

    return sorted((p for p in root_path.iterdir() if p.is_dir()), key=lambda p: p.name)


def _resolve_parquet_files(backend_dir: Path) -> list[str]:
    return sorted(str(p) for p in backend_dir.rglob("*.parquet"))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Dynamically parametrize `backend_dir` over whichever subfolders exist on disk.

    Runs at collection time (before fixtures execute), so we read the env var directly here
    rather than depending on the `three_body_data_root` fixture.
    """
    if "backend_dir" not in metafunc.fixturenames:
        return

    root = os.environ.get("THREE_BODY_DATA_ROOT", "")
    backend_dirs = _discover_backend_dirs(root) if root else []

    if not backend_dirs:
        metafunc.parametrize(
            "backend_dir",
            [
                pytest.param(
                    None,
                    marks=pytest.mark.skip(
                        reason=(
                            "THREE_BODY_DATA_ROOT not set (or has no backend subfolders). "
                            "Should point to a directory with one subfolder per parquet-writer "
                            "backend: 'export THREE_BODY_DATA_ROOT=/path/to/three_body_data'"
                        )
                    ),
                )
            ],
        )
        return

    metafunc.parametrize("backend_dir", backend_dirs, ids=[d.name for d in backend_dirs])


class TestThreeBodyMultiWriterIngestion:
    """Per-backend sanity checks: divisions validity, length consistency, no empty partitions."""

    def test_single_partition_read_has_valid_divisions(self, backend_dir: Path) -> None:
        """Baseline read (no `split_row_groups`) must always work, regardless of writer backend
        or whether the backend wrote one file or several.
        """
        paths = _resolve_parquet_files(backend_dir)
        assert paths, f"No parquet files found under {backend_dir}"

        ingestor = Ingestor(paths=paths)

        assert ingestor.fields
        assert are_divisions_valid(ingestor.array.divisions)
        assert len(ingestor.array.divisions) - 1 == ingestor.array.npartitions
        assert ingestor.array.npartitions == len(paths)
        assert ingestor.length == brute_force_length(paths)
        assert ingestor.length > 0

    def test_partition_queue_kfold_round_trip_has_no_empty_partitions(self, backend_dir: Path) -> None:
        """`PartitionQueue` + `KFold` must not produce empty partitions for any backend's output,
        mirroring `TestPartitionQueuePreservesDivisions` in tests/ml/test_kfold.py.
        """
        paths = _resolve_parquet_files(backend_dir)
        assert paths

        ingestor = Ingestor(paths=paths)

        if ingestor.array.npartitions < 2:
            pytest.skip(f"{backend_dir.name} produced a single partition; nothing to fold over")

        queue = PartitionQueue(ingestor.array)
        assert queue.array.divisions == ingestor.array.divisions  # PartitionQueue must not corrupt divisions

        kfold = KFold(
            fold_index=0,
            n_folds=min(3, ingestor.array.npartitions),
            divisions=ingestor.array.divisions,
            is_training=False,
        )

        total = 0
        for partition_id, slicing_index in kfold.partitions.items():
            sub_array = queue.load_partition_thread_safe(partition_id, slicing_index).compute()
            assert len(sub_array) > 0, f"{backend_dir.name}: partition {partition_id} was unexpectedly empty"
            total += len(sub_array)

        assert total > 0

    def test_multi_file_split_row_groups_is_rejected(self, backend_dir: Path) -> None:
        """For backends that wrote more than one parquet file, `split_row_groups=True` must be
        rejected outright (see module docstring) rather than silently losing data.
        """
        paths = _resolve_parquet_files(backend_dir)

        if len(paths) < 2:
            pytest.skip(f"{backend_dir.name} wrote a single parquet file; guard only applies to multi-file input")

        with pytest.raises(ValueError, match="split_row_groups"):
            Ingestor(paths=paths, reader_kwargs={"split_row_groups": True})

    def test_single_file_split_row_groups_has_valid_divisions(self, backend_dir: Path) -> None:
        """For backends that wrote a single parquet file, `split_row_groups=True` should still
        work and produce valid, correctly-lengthed divisions (see
        test_parquet_single_file_split_row_groups_has_valid_divisions in test_ingestion.py).
        """
        paths = _resolve_parquet_files(backend_dir)

        if len(paths) != 1:
            pytest.skip(f"{backend_dir.name} wrote {len(paths)} files; this test only applies to single-file output")

        ingestor = Ingestor(paths=paths, reader_kwargs={"split_row_groups": True})

        assert are_divisions_valid(ingestor.array.divisions)
        assert len(ingestor.array.divisions) - 1 == ingestor.array.npartitions
        assert ingestor.length == brute_force_length(paths)
