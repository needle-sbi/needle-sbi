"""Cross-writer-backend regression tests for the three-body-decay dataset.

These tests exercise `Ingestor` (and, transitively, the divisions brute-force fallbacks in
`needle.etl.array`) against parquet files produced by several different writer libraries, all
from the same underlying three-body-decay simulator output (see `needle.etl.conversion` and
`../../../three-body-decay/` -- the `three_body_decay` Monte Carlo package):

    pyarrow.parquet (write_table), pyarrow.dataset.write_dataset,
    pandas (engine="pyarrow"), pandas (engine="fastparquet"), fastparquet (native API),
    dask.dataframe, dask-awkward, polars, Ray Data.

Point the `THREE_BODY_DATA_ROOT` environment variable at ONE of:

1. A **raw `three_body_decay` numpy output directory** (i.e. containing
   `threebodydecay_{label}.npy` / `threebodydecay_labels_{label}.npy` / ... as produced by
   `three_body_decay.generator.save_data`, e.g. `three-body-decay/particle_data-v1/`). In this
   mode, this test module itself materializes one parquet subfolder per *installed* writer
   backend on the fly (into a temporary directory, not into `THREE_BODY_DATA_ROOT`), using
   `needle.etl.conversion.load_three_body_decay_awkward_array` as the common source of truth for
   the underlying event data. Backends whose library isn't installed (by default: fastparquet,
   polars, Ray Data -- none are needle-sbi dependencies) are skipped automatically. Only the
   first label discovered in the directory is used (multi-label coverage isn't the point of this
   stress test; use mode 2 below for a pre-generated, more exhaustive fixture set).
2. A directory that **already contains one subfolder per backend** (external generation, e.g.
   from a separate standalone project), matching the original design:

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
actually present/generated, so this suite degrades gracefully as backends become available.

Note:
    `Ingestor` currently refuses `split_row_groups=True` combined with more than one resolved
    input file (see `needle.etl.dask_ingestor.Ingestor.__init__`), because the installed
    dask_awkward version silently drops all but the first file's rows in that combination. So
    for any backend directory containing multiple parquet files, this suite asserts that
    combination *raises* rather than attempting to treat it as a working case.
"""

import importlib
import os
import tempfile
from pathlib import Path
from typing import Callable, Dict, Tuple

import awkward as ak
import pytest

from needle.etl.array import are_divisions_valid, brute_force_length
from needle.etl.conversion import (
    _discover_three_body_decay_labels,
    load_three_body_decay_awkward_array,
)
from needle.etl.dask_ingestor import Ingestor
from needle.ml.datasets.io import PartitionQueue
from needle.ml.datasets.kfold import KFold

#: Number of events used when materializing backend directories on the fly from a raw numpy
#: directory (mode 1 above). Kept small so the full backend matrix runs quickly in CI; point
#: THREE_BODY_DATA_ROOT at a pre-generated directory (mode 2) for full-scale testing.
ON_THE_FLY_N_EVENTS = 5000

#: Modules that must be importable for a given backend to run. Backends not listed here only
#: depend on packages already required by needle-sbi (pyarrow, pandas, dask, dask_awkward).
_OPTIONAL_BACKEND_MODULES: Dict[str, str] = {
    "pandas_fastparquet": "fastparquet",
    "fastparquet": "fastparquet",
    "polars": "polars",
    "ray_data": "ray",
}

#: Cache of already-materialized backend roots, keyed by (numpy_dir, label), so that generation
#: only happens once per session even though `pytest_generate_tests` runs once per test function.
_GENERATED_ROOTS_CACHE: Dict[Tuple[str, str], Path] = {}


def _is_backend_installed(backend_name: str) -> bool:
    module_name = _OPTIONAL_BACKEND_MODULES.get(backend_name)

    if module_name is None:
        return True

    try:
        importlib.import_module(module_name)
        return True
    except ImportError:
        return False


def _flatten_to_pandas(array: ak.Array):
    """Flatten a nested three-body-decay Awkward Array into a flat pandas DataFrame.

    Nested fields (e.g. `particle_1.E`) become underscore-joined flat columns (`particle_1_E`),
    since pandas/dask.dataframe/polars/fastparquet don't natively support nested struct columns
    the way awkward/pyarrow do. `needle.etl.array.NestedArrayIndexer` already treats `_` as a
    valid nested-field separator, so `Ingestor` reads these back transparently.
    """
    import pandas as pd

    flat_columns = {}

    for field in array.fields:
        sub_array = array[field]

        if hasattr(sub_array, "fields") and sub_array.fields:
            for sub_field in sub_array.fields:
                flat_columns[f"{field}_{sub_field}"] = ak.to_numpy(sub_array[sub_field])
        else:
            flat_columns[field] = ak.to_numpy(sub_array)

    return pd.DataFrame(flat_columns)


def _write_pyarrow_table(array: ak.Array, output_dir: Path) -> None:
    import pyarrow.parquet as pq

    # Explicit row_group_size so this single-file backend also exercises multiple row groups
    # per file (relevant to the single-file split_row_groups=True repair path), not just the
    # multi-file case that other backends provide.
    pq.write_table(ak.to_arrow_table(array), output_dir / "data.parquet", row_group_size=1000)


def _write_pyarrow_dataset(array: ak.Array, output_dir: Path) -> None:
    import pyarrow.dataset as ds

    ds.write_dataset(ak.to_arrow_table(array), output_dir, format="parquet", max_rows_per_group=1000)


def _write_pandas_pyarrow(array: ak.Array, output_dir: Path) -> None:
    _flatten_to_pandas(array).to_parquet(output_dir / "data.parquet", engine="pyarrow", row_group_size=1000)


def _write_pandas_fastparquet(array: ak.Array, output_dir: Path) -> None:
    _flatten_to_pandas(array).to_parquet(output_dir / "data.parquet", engine="fastparquet")


def _write_fastparquet_native(array: ak.Array, output_dir: Path) -> None:
    import fastparquet

    fastparquet.write(str(output_dir / "data.parquet"), _flatten_to_pandas(array))


def _write_dask_dataframe(array: ak.Array, output_dir: Path) -> None:
    import dask.dataframe as dd

    dd.from_pandas(_flatten_to_pandas(array), npartitions=3).to_parquet(str(output_dir), write_index=False)


def _write_dask_awkward(array: ak.Array, output_dir: Path) -> None:
    import dask_awkward as dak

    dak.to_parquet(dak.from_awkward(array, npartitions=3), str(output_dir))


def _write_polars(array: ak.Array, output_dir: Path) -> None:
    import polars as pl

    pl.from_pandas(_flatten_to_pandas(array)).write_parquet(output_dir / "data.parquet")


def _write_ray_data(array: ak.Array, output_dir: Path) -> None:
    import ray.data

    ray.data.from_pandas(_flatten_to_pandas(array)).write_parquet(str(output_dir))


#: One writer callable per backend name; each takes `(ak.Array, output_dir: Path)`.
_BACKEND_WRITERS: Dict[str, Callable[[ak.Array, Path], None]] = {
    "pyarrow_table": _write_pyarrow_table,
    "pyarrow_dataset": _write_pyarrow_dataset,
    "pandas_pyarrow": _write_pandas_pyarrow,
    "pandas_fastparquet": _write_pandas_fastparquet,
    "fastparquet": _write_fastparquet_native,
    "dask_dataframe": _write_dask_dataframe,
    "dask_awkward": _write_dask_awkward,
    "polars": _write_polars,
    "ray_data": _write_ray_data,
}


def _is_raw_numpy_dir(path: Path) -> bool:
    return any(path.glob("threebodydecay_labels_*.npy"))


def _generate_backend_dirs_from_numpy(numpy_dir: Path) -> Path:
    """Materialize one subfolder per *installed* parquet-writer backend from raw
    `three_body_decay` numpy output, caching the result so repeated calls (once per test
    function, via `pytest_generate_tests`) don't regenerate the data.
    """
    labels = _discover_three_body_decay_labels(numpy_dir)

    if not labels:
        raise FileNotFoundError(f"No 'threebodydecay_labels_*.npy' files found under {numpy_dir}")

    label = labels[0]
    cache_key = (str(numpy_dir), label)

    if cache_key in _GENERATED_ROOTS_CACHE:
        return _GENERATED_ROOTS_CACHE[cache_key]

    array = load_three_body_decay_awkward_array(numpy_dir, label)[:ON_THE_FLY_N_EVENTS]
    output_root = Path(tempfile.mkdtemp(prefix="three_body_decay_multi_writer_"))

    for backend_name, writer in _BACKEND_WRITERS.items():
        if not _is_backend_installed(backend_name):
            continue

        backend_dir = output_root / backend_name
        backend_dir.mkdir(parents=True, exist_ok=True)
        writer(array, backend_dir)

    _GENERATED_ROOTS_CACHE[cache_key] = output_root
    return output_root


def _resolve_backend_root(root: str) -> Path:
    root_path = Path(root)

    if _is_raw_numpy_dir(root_path):
        return _generate_backend_dirs_from_numpy(root_path)

    return root_path


def _discover_backend_dirs(root: str) -> list[Path]:
    if not root:
        return []

    root_path = _resolve_backend_root(root)

    if not root_path.is_dir():
        return []

    return sorted((p for p in root_path.iterdir() if p.is_dir()), key=lambda p: p.name)


def _resolve_parquet_files(backend_dir: Path) -> list[str]:
    return sorted(str(p) for p in backend_dir.rglob("*.parquet"))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Dynamically parametrize `backend_dir` over whichever subfolders exist/are generated.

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
                            "THREE_BODY_DATA_ROOT not set (or has no backend subfolders and isn't "
                            "a raw three_body_decay numpy directory). Point it at either a raw "
                            "simulator numpy output directory (e.g. "
                            "three-body-decay/particle_data-v1) or a directory with one subfolder "
                            "per writer backend: 'export THREE_BODY_DATA_ROOT=/path/to/data'"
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
