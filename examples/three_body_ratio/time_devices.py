"""Time the pseudo-model of a finished run for each execution method on one and several GPUs.

    python time_devices.py --results runs/three_body_ratio --test data/three_body_ratio_test.parquet \
        --output figures/devices

Every configuration is the same loaded run, so the comparison is like for like: the serial, the
vectorised and the automatic method, each on 1, 2, ... GPUs of the node. Times are the median of
five calls after two warm-up calls with the input already on the first device. The time to load
the run is recorded separately. Writes ``timing_devices.json`` and ``execution_devices`` (PNG, PDF).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from evaluate import AQUA, BLUE, INK, ORANGE, SURFACE, load_events, save  # noqa: E402

import needle  # noqa: E402

METHODS = {"sequential": "Serial", "vectorized": "Vectorised", "auto": "Auto"}


def synchronize() -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def time_configuration(model: torch.nn.Module, x: np.ndarray, batch_sizes: List[int]) -> Dict[str, float]:
    """Median time per call in milliseconds for each batch size."""
    timings = {}
    for batch_size in batch_sizes:
        batch = torch.from_numpy(x[:batch_size]).to("cuda:0")
        samples = []
        for i in range(7):
            synchronize()
            start = time.perf_counter()
            model(batch)
            synchronize()
            if i >= 2:  # two warm-up calls, which also calibrate "auto"
                samples.append((time.perf_counter() - start) * 1e3)
        timings[str(batch_size)] = float(np.median(samples))
    return timings


def plot(summary: Dict[str, Any], output: Path) -> None:
    """One panel per method; one line per number of GPUs."""
    batch_sizes = summary["batch_sizes"]
    figure, axes = plt.subplots(1, len(METHODS), figsize=(4.3 * len(METHODS), 3.9), sharey=True)
    for axis, (method, label) in zip(axes, METHODS.items()):
        for colour, marker, n_devices in zip((BLUE, ORANGE, AQUA), ("o", "s", "^"), summary["device_counts"]):
            times = summary["time_per_call_ms"][method][str(n_devices)]
            axis.plot(
                batch_sizes,
                [times[str(b)] for b in batch_sizes],
                color=colour,
                marker=marker,
                linewidth=2,
                markersize=6,
                markeredgecolor=SURFACE,
                label=f"{n_devices} GPU" + ("s" if n_devices > 1 else ""),
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("Batch size (events)")
        axis.set_title(label, fontsize=12, loc="left", color=INK)
    axes[0].set_ylabel("Time per call (ms)")
    axes[0].legend()
    save(figure, output, "execution_devices")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="Results directory of the finished run")
    parser.add_argument("--test", type=Path, required=True, help="three_body_ratio_test.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[256, 1024, 4096, 16384, 65536, 131072])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    n_available = torch.cuda.device_count()
    if n_available == 0:
        raise SystemExit("time_devices.py needs at least one GPU")
    device_counts = [n for n in (1, 2, 4, 8) if n <= n_available]
    x = load_events(args.test, max(args.batch_sizes))["x"]

    summary: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "n_networks": len(needle.read_dag(args.results).leaves),
        "n_devices_available": n_available,
        "device_counts": device_counts,
        "batch_sizes": args.batch_sizes,
        "time_per_call_ms": {method: {} for method in METHODS},
        "load_seconds": {method: {} for method in METHODS},
        "plan": {},
    }
    check = torch.from_numpy(x[:4096]).to("cuda:0")
    reference = None
    largest_difference = 0.0
    for method in METHODS:
        for n_devices in device_counts:
            start = time.perf_counter()
            model = needle.load(args.results, execution=method, devices=n_devices)  # type: ignore[arg-type]
            synchronize()
            summary["load_seconds"][method][str(n_devices)] = time.perf_counter() - start
            output = model(check)
            reference = output if reference is None else reference
            largest_difference = max(largest_difference, float((output - reference).abs().max()))
            summary["time_per_call_ms"][method][str(n_devices)] = time_configuration(model, x, args.batch_sizes)
            summary["plan"][f"{method}/{n_devices}"] = model.plan
            print(method, n_devices, summary["time_per_call_ms"][method][str(n_devices)], flush=True)
            del model
            torch.cuda.empty_cache()
    summary["largest_output_difference"] = largest_difference

    (args.output / "timing_devices.json").write_text(json.dumps(summary, indent=2))
    plot(summary, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=2))


if __name__ == "__main__":
    main()
