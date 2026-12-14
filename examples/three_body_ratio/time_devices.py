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
from evaluate import BLUE, OCHRE, RED, WIDTH, load_events, save  # noqa: E402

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
    figure, axes = plt.subplots(1, len(METHODS), figsize=(2 * WIDTH + 0.4, 2.5), sharey=True, constrained_layout=True)
    styles = ((BLUE, "o", "-"), (RED, "s", (0, (4, 1.2))), (OCHRE, "^", (0, (1, 1))))
    for axis, (method, label) in zip(axes, METHODS.items()):
        for (colour, marker, dashes), n_devices in zip(styles, summary["device_counts"]):
            times = summary["time_per_call_ms"][method][str(n_devices)]
            axis.plot(
                batch_sizes,
                [times[str(b)] for b in batch_sizes],
                color=colour,
                marker=marker,
                linestyle=dashes,
                label=f"{n_devices} GPU" + ("s" if n_devices > 1 else ""),
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("Batch size (events)")
        axis.set_title(label, loc="left")
    axes[0].set_ylabel("Time per call (ms)")
    axes[0].legend()
    save(figure, output, "execution_devices")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="Results directory of the finished run")
    parser.add_argument("--test", type=Path, help="three_body_ratio_test.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[256, 1024, 4096, 16384, 65536, 131072])
    parser.add_argument("--replot", action="store_true", help="Redraw the figure from an existing timing_devices.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replot:
        plot(json.loads((args.output / "timing_devices.json").read_text()), args.output)
        return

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
    write(summary, args.output)


def write(summary: Dict[str, Any], output: Path) -> None:
    (output / "timing_devices.json").write_text(json.dumps(summary, indent=2))
    plot(summary, output)
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=2))


if __name__ == "__main__":
    main()
