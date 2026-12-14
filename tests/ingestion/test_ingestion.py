from pathlib import Path
from typing import Callable

import awkward as ak
import numpy as np
import pytest

from needle.etl.array import are_divisions_valid
from needle.etl.dask_ingestor import Ingestor
from tests.conftest import ArrayField


def test_parquet_file_simple(make_parquet_file: Callable) -> None:
    """Test reading a simple parquet file with the Ingestor class

    TODO:
        - length of ingestor array
        - check nestedness
        - check shape
    """

    test_template = ArrayField(dtype=np.float32, shape=(100, 1, 1))
    parquet_file = make_parquet_file(columns={"pt": test_template}, file_name="simple")
    ingestor = Ingestor(paths=parquet_file, columns="pt")
    assert ingestor.fields == ["pt"]
    assert ingestor.num_classes == 1
    assert ingestor.SEPARATOR == "."
    assert ingestor.length == 100

    array = ingestor.array.compute()
    assert len(array) == 100
    with pytest.raises(ValueError):
        ingestor["Lepton"]
    with pytest.raises(ValueError):
        ingestor["Lepton-pt"]
    with pytest.raises(ValueError):
        ingestor["Non-existent.column"]


@pytest.fixture
def nested_file(make_parquet_file: Callable):
    test_template = ArrayField(dtype=np.float32, shape=(100, 1, 1))
    return make_parquet_file(
        columns={
            "Lepton": {
                "pt": test_template,
                "eta": test_template,
            }
        },
        file_name="nested",
    )


def test_parquet_file_nested(nested_file) -> None:
    ingestor = Ingestor(paths=nested_file)
    assert ingestor.fields == ["Lepton.pt", "Lepton.eta"]
    assert ingestor.num_classes == 2
    assert ingestor.SEPARATOR == "."
    assert ingestor.length == 100


def test_parquet_single_file_split_row_groups_has_valid_divisions(tmp_path: Path) -> None:
    """Regression test: a single parquet file split into multiple dask partitions by row group
    must still produce strictly increasing, non-zero interior divisions.

    `dak.from_parquet(..., split_row_groups=True)` correctly creates one partition per row group,
    but `eager_compute_divisions()` collapses every interior/trailing boundary to zero for this
    case. `Ingestor` must detect this and reconstruct the boundaries from the file's own
    row-group metadata (see `needle.etl.array.brute_force_row_group_divisions`).
    """
    n_rows = 1000
    n_row_groups = 10
    path = str(tmp_path / "multi_row_group.parquet")
    array = ak.Array({"pt": np.arange(n_rows, dtype=np.float32)})
    ak.to_parquet(array, path, row_group_size=n_rows // n_row_groups)

    ingestor = Ingestor(paths=path, reader_kwargs={"split_row_groups": True})

    assert ingestor.array.npartitions == n_row_groups
    assert len(ingestor.array.divisions) == n_row_groups + 1
    assert are_divisions_valid(ingestor.array.divisions)
    assert ingestor.array.divisions[0] == 0
    assert ingestor.array.divisions[-1] == n_rows
    assert ingestor.length == n_rows


def _make_multi_row_group_files(
    tmp_path: Path, n_files: int, n_row_groups_per_file: int, n_rows_per_file: int
) -> list[str]:
    paths: list[str] = []

    for i in range(n_files):
        path = str(tmp_path / f"file_{i}.parquet")
        array = ak.Array({"pt": np.arange(n_rows_per_file, dtype=np.float32)})
        ak.to_parquet(array, path, row_group_size=n_rows_per_file // n_row_groups_per_file)
        paths.append(path)

    return paths


def test_parquet_multi_file_split_row_groups_raises(tmp_path: Path) -> None:
    """Defensive guard: `split_row_groups=True` combined with more than one input parquet file
    must raise a clear, loud error rather than silently proceeding.

    The installed `dask_awkward` version silently reads *only the first file's row groups* in
    this combination, discarding the rest without raising -- a data-loss bug, not merely a
    divisions metadata bug (confirmed directly: `dak.from_parquet([f0, f1, f2],
    split_row_groups=True).compute()` returns only `f0`'s rows). `Ingestor` must refuse this
    combination outright until it is fixed upstream, instead of returning partially-read data.
    """
    n_files = 3
    n_row_groups_per_file = 4
    n_rows_per_file = 400
    paths = _make_multi_row_group_files(tmp_path, n_files, n_row_groups_per_file, n_rows_per_file)

    with pytest.raises(ValueError, match="split_row_groups"):
        Ingestor(paths=paths, reader_kwargs={"split_row_groups": True})

    # Also rejected via a glob pattern and a directory path, not just an explicit file list.
    with pytest.raises(ValueError, match="split_row_groups"):
        Ingestor(paths=str(tmp_path / "*.parquet"), reader_kwargs={"split_row_groups": True})


def test_parquet_multi_file_split_row_groups_single_file_still_allowed(tmp_path: Path) -> None:
    """A single-file input with `split_row_groups=True` must still work -- the guard only rejects
    the *multi-file* combination, since the single-file case doesn't hit the dask_awkward bug
    above (see `test_parquet_single_file_split_row_groups_has_valid_divisions`).
    """
    paths = _make_multi_row_group_files(tmp_path, n_files=1, n_row_groups_per_file=4, n_rows_per_file=400)

    ingestor = Ingestor(paths=paths[0], reader_kwargs={"split_row_groups": True})

    assert ingestor.array.npartitions == 4
    assert ingestor.length == 400


def test_brute_force_row_group_divisions_concatenates_across_files(tmp_path: Path) -> None:
    """Unit test of the generalized `brute_force_row_group_divisions`, independent of `Ingestor`
    (which currently cannot exercise the multi-file case through `dak.from_parquet`, see the
    guard tests above): given several files' parquet metadata directly, it must concatenate
    per-row-group boundaries across all files in order.
    """
    from needle.etl.array import brute_force_row_group_divisions

    n_files = 3
    n_row_groups_per_file = 4
    n_rows_per_file = 400
    paths = _make_multi_row_group_files(tmp_path, n_files, n_row_groups_per_file, n_rows_per_file)

    divisions = brute_force_row_group_divisions(paths)

    assert len(divisions) == n_files * n_row_groups_per_file + 1
    assert are_divisions_valid(divisions)
    assert divisions[0] == 0
    assert divisions[-1] == n_files * n_rows_per_file


class _FakeDaskArray:
    """Minimal stand-in for a dask_awkward.Array, exposing only what `_inspect_array` touches."""

    def __init__(self, fields: list[str], divisions: tuple, npartitions: int) -> None:
        self.fields = fields
        self.divisions = divisions
        self.npartitions = npartitions
        self._divisions = divisions


def test_inspect_array_raises_on_row_group_divisions_length_mismatch(tmp_path: Path) -> None:
    """The per-row-group brute-force reconstruction must raise a clear error, rather than
    silently using mismatched divisions, if the reconstructed length doesn't match `npartitions`
    (e.g. an unsupported splitting scheme where more than one row group maps to a partition).
    """
    path = tmp_path / "single.parquet"
    array = ak.Array({"pt": np.arange(100, dtype=np.float32)})
    ak.to_parquet(array, path, row_group_size=25)  # 4 physical row groups

    # Claims only 2 partitions, so the reconstructed 4-row-group divisions (length 5) mismatch.
    fake_array = _FakeDaskArray(fields=["pt"], divisions=(0, 0, 0), npartitions=2)

    ingestor = Ingestor.__new__(Ingestor)
    ingestor.array = fake_array
    ingestor._multi_file_row_group_divisions = False

    with pytest.raises(ValueError, match="Reconstructed divisions"):
        ingestor._inspect_array(fake_array, str(path))
