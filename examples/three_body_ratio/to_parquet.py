"""Convert the output of ``generate.py`` to the parquet layout NEEDLE trains on.

    python to_parquet.py --input data/ --output data/

Writes ``three_body_ratio_{train,test}.parquet`` with one row per event: the nested four-vectors
``particle_1.{E,px,py,pz}`` ... ``particle_3.*`` (the layout of
`needle.etl.conversion.convert_numpy_to_parquet`), the class ``label`` and the exact log-densities
``logp0`` and ``logp1`` under both hypotheses.

The training file is one file with several row groups: NEEDLE reads each row group as a partition,
and the k-fold split is made of contiguous event ranges over those partitions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import awkward as ak
import numpy as np

COMPONENTS = ("E", "px", "py", "pz")


def convert(npz_path: Path, parquet_path: Path, row_group_size: int) -> int:
    arrays = np.load(npz_path)
    events = arrays["events"]  # (n_events, 3, 4)
    columns = {
        f"particle_{particle + 1}": ak.zip(
            {name: np.ascontiguousarray(events[:, particle, i]) for i, name in enumerate(COMPONENTS)}
        )
        for particle in range(events.shape[1])
    }
    columns["label"] = arrays["label"].astype(np.float32)
    columns["logp0"] = arrays["logp0"]
    columns["logp1"] = arrays["logp1"]
    ak.to_parquet(ak.Array(columns), parquet_path, row_group_size=row_group_size)
    return len(events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Directory holding three_body_ratio_*.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--row-group-size", type=int, default=50_000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        target = args.output / f"three_body_ratio_{split}.parquet"
        n_events = convert(args.input / f"three_body_ratio_{split}.npz", target, args.row_group_size)
        print(f"{target}: {n_events} events")


if __name__ == "__main__":
    main()
