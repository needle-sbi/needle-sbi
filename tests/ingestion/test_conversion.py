import json
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from needle.etl.conversion import (
    THREE_BODY_DECAY_TRUTH_SUFFIXES,
    convert_numpy_to_parquet,
)
from needle.etl.dask_ingestor import Ingestor


@pytest.fixture
def make_three_body_decay_numpy(tmp_path: Path) -> Callable[..., Path]:
    """Write synthetic `three_body_decay.generator.save_data`-shaped numpy files.

    Mirrors the on-disk schema documented in `needle.etl.conversion.convert_numpy_to_parquet`,
    without depending on the actual `three_body_decay` package being installed.
    """

    def _make(
        label: str = "0",
        n_events: int = 20,
        n_particles: int = 3,
        with_truth: bool = True,
        with_meta: bool = True,
        input_dir: Path | None = None,
    ) -> Path:
        input_dir = input_dir or (tmp_path / "numpy_input")
        input_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(42)
        events = rng.random((n_events, n_particles, 4))
        np.save(input_dir / f"threebodydecay_{label}.npy", events)
        np.save(input_dir / f"threebodydecay_labels_{label}.npy", np.full(n_events, float(label)))

        if with_truth:
            for suffix in THREE_BODY_DECAY_TRUTH_SUFFIXES:
                if suffix == "sign":
                    np.save(input_dir / f"threebodydecay_sign_{label}.npy", np.ones(n_events, dtype=np.int8))
                else:
                    np.save(input_dir / f"threebodydecay_{suffix}_{label}.npy", rng.random(n_events))

        if with_meta:
            meta = {
                "Gamma": 1.23,
                "V_angles": 4.56,
                "dPhi3": 7.89,
                "label": str(label),
                "n_events": n_events,
                "config": {"M": 1.864, "m1": 0.139, "m2": 0.139, "m3": 0.139},
            }
            with open(input_dir / f"threebodydecay_meta_{label}.json", "w") as f:
                json.dump(meta, f)

        return input_dir

    return _make


def test_convert_numpy_to_parquet_basic(make_three_body_decay_numpy: Callable, tmp_path: Path) -> None:
    input_dir = make_three_body_decay_numpy(label="0", n_events=30)
    output_dir = tmp_path / "output"

    paths = convert_numpy_to_parquet(input_dir, output_dir)

    assert len(paths) == 1
    assert Path(paths[0]).exists()
    assert (output_dir / "threebodydecay_meta_0.json").exists()

    ingestor = Ingestor(paths[0])
    assert ingestor.length == 30

    expected_fields = (
        {f"particle_{p}.{c}" for p in (1, 2, 3) for c in ("E", "px", "py", "pz")}
        | {"label"}
        | set(THREE_BODY_DECAY_TRUTH_SUFFIXES)
    )
    assert set(ingestor.fields) == expected_fields

    array = ingestor.array.compute()
    assert array["label"].to_list() == [0.0] * 30
    assert array["sign"].to_list() == [1] * 30


def test_convert_numpy_to_parquet_without_optional_truth_arrays(
    make_three_body_decay_numpy: Callable, tmp_path: Path
) -> None:
    """Events+labels are always required, but truth/weight arrays are optional -- missing files
    must be silently skipped, not raise.
    """
    input_dir = make_three_body_decay_numpy(label="0", n_events=15, with_truth=False, with_meta=False)
    output_dir = tmp_path / "output"

    paths = convert_numpy_to_parquet(input_dir, output_dir)

    ingestor = Ingestor(paths[0])
    expected_fields = {f"particle_{p}.{c}" for p in (1, 2, 3) for c in ("E", "px", "py", "pz")} | {"label"}
    assert set(ingestor.fields) == expected_fields
    assert not (output_dir / "threebodydecay_meta_0.json").exists()


def test_convert_numpy_to_parquet_discovers_all_labels(make_three_body_decay_numpy: Callable, tmp_path: Path) -> None:
    input_dir = tmp_path / "numpy_input"
    make_three_body_decay_numpy(label="0", n_events=10, input_dir=input_dir)
    make_three_body_decay_numpy(label="1", n_events=12, input_dir=input_dir)
    output_dir = tmp_path / "output"

    paths = convert_numpy_to_parquet(input_dir, output_dir)

    assert len(paths) == 2
    lengths = sorted(Ingestor(p).length for p in paths)
    assert lengths == [10, 12]


def test_convert_numpy_to_parquet_skips_existing_by_default(
    make_three_body_decay_numpy: Callable, tmp_path: Path
) -> None:
    input_dir = make_three_body_decay_numpy(label="0", n_events=10)
    output_dir = tmp_path / "output"

    convert_numpy_to_parquet(input_dir, output_dir)
    output_path = output_dir / "threebodydecay_0.parquet"
    original_mtime = output_path.stat().st_mtime_ns

    # Regenerate source data with a different event count, then re-convert with skip_existing=True
    # (the default): the stale output file must be left untouched, not regenerated.
    make_three_body_decay_numpy(label="0", n_events=99, input_dir=input_dir)
    convert_numpy_to_parquet(input_dir, output_dir)

    assert output_path.stat().st_mtime_ns == original_mtime
    assert Ingestor(str(output_path)).length == 10


def test_convert_numpy_to_parquet_raises_on_missing_events_file(tmp_path: Path) -> None:
    input_dir = tmp_path / "numpy_input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    with pytest.raises(FileNotFoundError, match="events"):
        convert_numpy_to_parquet(input_dir, output_dir, labels=["0"])
