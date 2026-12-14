"""Flatten benchmark results into a CSV and print a per-strategy summary.

    python -m benchmarks.pseudo_model.summarise <results dir> [--baseline estimator_sequential]

Works on a partial results directory, so it can be run while the benchmark is still going.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

_COLUMNS = [
    "job_id",
    "series_name",
    "hidden_dim",
    "n_hidden",
    "n_network_params",
    "num_ensembles",
    "folds",
    "n_networks",
    "strategy",
    "test_size",
    "median_ms",
    "p16_ms",
    "p84_ms",
    "time_per_sample_us",
    "peak_memory_mb",
    "load_s",
    "max_abs_diff",
    "error",
]


def load_rows(results_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(results_dir.glob("benchmark_job_*.json")):
        with open(path) as f:
            content = json.load(f)
        param_set = content["metadata"]["param_set"]
        for result in content["results"]:
            row = {**param_set, **{k: v for k, v in result.items() if k not in ("param_set", "samples_ms")}}
            if "median_ms" in row:
                row["time_per_sample_us"] = row["median_ms"] * 1e3 / row["test_size"]
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--baseline", default="estimator_sequential")
    args = parser.parse_args()

    rows = load_rows(args.results_dir)
    with open(args.results_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n_jobs = len({row["job_id"] for row in rows})
    print(f"{n_jobs} job(s), {len(rows)} measurements -> {args.results_dir / 'summary.csv'}")

    timed = [row for row in rows if "median_ms" in row]
    baseline: Dict[Tuple[int, int], float] = {
        (row["job_id"], row["test_size"]): row["median_ms"] for row in timed if row["strategy"] == args.baseline
    }
    by_cell: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in timed:
        by_cell[(row["test_size"], row["strategy"])].append(row)

    print(f"\nSpeed-up over {args.baseline} (median call time; >1 is faster), across grid points:")
    print(f"{'batch':>7} {'strategy':<22} {'n':>4} {'median':>8} {'p16':>8} {'p84':>8} {'max':>8} {'us/sample':>10}")
    for (batch_size, strategy), cell in sorted(by_cell.items()):
        speedups = [
            baseline[(row["job_id"], batch_size)] / row["median_ms"]
            for row in cell
            if (row["job_id"], batch_size) in baseline
        ]
        if not speedups:
            continue
        ordered = sorted(speedups)
        p16 = ordered[int(0.16 * (len(ordered) - 1))]
        p84 = ordered[int(round(0.84 * (len(ordered) - 1)))]
        per_sample = statistics.median(row["time_per_sample_us"] for row in cell)
        print(
            f"{batch_size:>7} {strategy:<22} {len(speedups):>4} {statistics.median(speedups):>8.2f} "
            f"{p16:>8.2f} {p84:>8.2f} {max(speedups):>8.2f} {per_sample:>10.3f}"
        )

    errors = [row for row in rows if row.get("error")]
    if errors:
        print(f"\n{len(errors)} measurement(s) failed:")
        counts: Dict[Tuple[str, str], int] = defaultdict(int)
        for row in errors:
            counts[(row["strategy"], row["error"].split(":")[0])] += 1
        for (strategy, kind), count in sorted(counts.items()):
            print(f"  {strategy}: {kind} x{count}")

    worst = max((row.get("max_abs_diff") or 0.0 for row in timed), default=0.0)
    print(f"\nLargest output difference between strategies: {worst:.3g}")


if __name__ == "__main__":
    main()
