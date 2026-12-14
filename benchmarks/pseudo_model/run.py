"""Time every pseudo-model strategy over the grid.

    python -m benchmarks.pseudo_model.run --output <dir> [--grid grid.yaml] [--device cuda]

For each job a synthetic run is written to ``--work-dir``, every strategy is loaded once and timed at
every batch size, and one ``benchmark_job_<id>.json`` is written to ``--output``. Jobs whose file
already exists are skipped, so an interrupted benchmark resumes where it stopped.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from benchmarks.pseudo_model.grid import expand, load_grid
from benchmarks.pseudo_model.synth import ESTIMATOR, write_run
from needle.api.eval import Estimator
from needle.api.pseudo_model import PseudoModel

Call = Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def _estimator(execution: str) -> Callable[[Path, str], Call]:
    def build(path: Path, device: str) -> Call:
        model = Estimator(path, ESTIMATOR, device=device, execution=execution)  # type: ignore[arg-type]
        return lambda x: model(x)

    return build


def _pseudo(execution: str, all_devices: bool = False) -> Callable[[Path, str], Call]:
    def build(path: Path, device: str) -> Call:
        devices = torch.cuda.device_count() if all_devices and device.startswith("cuda") else None
        model = PseudoModel(path, device=device, execution=execution, devices=devices)  # type: ignore[arg-type]
        return lambda x: model(x, return_std=True)  # type: ignore[return-value]

    return build


# Every strategy returns (mean, std), so all of them do the same work.
STRATEGIES: Dict[str, Callable[[Path, str], Call]] = {
    "estimator_sequential": _estimator("sequential"),
    "estimator_parallel": _estimator("parallel"),
    "estimator_vectorized": _estimator("vectorized"),
    "pseudo_sequential": _pseudo("sequential"),
    "pseudo_vectorized": _pseudo("vectorized"),
    "pseudo_auto": _pseudo("auto"),
    "pseudo_auto_multigpu": _pseudo("auto", all_devices=True),  # every visible GPU
}


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _release(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def _percentile(samples: List[float], q: float) -> float:
    ordered = sorted(samples)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _time_calls(call: Call, x: torch.Tensor, device: str, settings: Dict[str, Any]) -> Tuple[List[float], torch.Tensor]:
    """Per-call latency in ms. The input already lives on `device`; every call is synchronised."""
    for _ in range(settings["warmup_iterations"]):
        mean, _ = call(x)
    _sync(device)

    samples: List[float] = []
    started = time.perf_counter()
    while len(samples) < settings["max_tests"]:
        t0 = time.perf_counter()
        mean, _ = call(x)
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1e3)
        if len(samples) >= settings["min_tests"] and time.perf_counter() - started > settings["time_budget_s"]:
            break

    return samples, mean


def run_job(job: Dict[str, Any], grid: Dict[str, Any], device: str, work_dir: Path) -> List[Dict[str, Any]]:
    run_path = Path(tempfile.mkdtemp(prefix=f"job_{job['job_id']:04d}_", dir=work_dir))
    results: List[Dict[str, Any]] = []
    reference: Dict[int, torch.Tensor] = {}

    try:
        write_run(run_path, job["num_ensembles"], job["folds"], job["num_features"], job["hidden_dim"], job["n_hidden"])
        generator = torch.Generator().manual_seed(job["job_id"])
        inputs = {b: torch.randn(b, job["num_features"], generator=generator) for b in grid["batch_sizes"]}

        for strategy in grid["strategies"]:
            call: Optional[Call] = None
            load_s: Optional[float] = None
            try:
                t0 = time.perf_counter()
                call = STRATEGIES[strategy](run_path, device)
                _sync(device)
                load_s = time.perf_counter() - t0
            except Exception as exc:  # a strategy that cannot load is a result, not a crash
                results.append({"strategy": strategy, "error": f"load: {type(exc).__name__}: {exc}"[:500]})
                _release(device)
                continue

            for batch_size, x_cpu in inputs.items():
                entry: Dict[str, Any] = {
                    "strategy": strategy,
                    "test_size": batch_size,
                    "load_s": load_s,
                    "param_set": job,
                }
                try:
                    x = x_cpu.to(device)
                    if device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats()
                    samples, mean = _time_calls(call, x, device, grid["benchmark"])
                    mean = mean.detach().float().cpu()
                    reference.setdefault(batch_size, mean)
                    entry.update(
                        total_time=statistics.fmean(samples),
                        breakdown={"forward_pass": statistics.fmean(samples)},
                        median_ms=statistics.median(samples),
                        p16_ms=_percentile(samples, 0.16),
                        p84_ms=_percentile(samples, 0.84),
                        min_ms=min(samples),
                        samples_ms=samples,
                        peak_memory_mb=(
                            torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
                        ),
                        max_abs_diff=float((mean - reference[batch_size]).abs().max()) if mean.numel() else 0.0,
                    )
                    del x, mean
                except Exception as exc:  # typically out of memory at the largest sizes
                    entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
                    _release(device)

                results.append(entry)

            del call
            _release(device)
    finally:
        shutil.rmtree(run_path, ignore_errors=True)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="Directory for benchmark_job_<id>.json files")
    parser.add_argument("--grid", type=Path, default=Path(__file__).parent / "grid.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()), help="Scratch for synthetic runs")
    parser.add_argument("--shard", type=int, default=0, help="Run jobs with job_id %% total-shards == shard")
    parser.add_argument("--total-shards", type=int, default=1)
    parser.add_argument("--strategies", nargs="+", choices=sorted(STRATEGIES), help="Override the grid's strategies")
    parser.add_argument("--max-jobs", type=int, default=None, help="Stop after this many jobs (smoke tests)")
    parser.add_argument("--force", action="store_true", help="Re-run jobs whose result file exists")
    args = parser.parse_args()

    grid = load_grid(args.grid)
    if args.strategies:
        grid["strategies"] = args.strategies
    jobs = [job for job in expand(grid) if job["job_id"] % args.total_shards == args.shard]
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]

    args.output.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    device_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else platform.processor() or "cpu"
    metadata = {
        "device": args.device,
        "device_name": device_name,
        "torch": torch.__version__,
        "hostname": platform.node(),
        "batch_sizes": grid["batch_sizes"],
        **grid["benchmark"],
    }
    print(f"{len(jobs)} job(s) on {device_name} -> {args.output}", flush=True)

    for n_done, job in enumerate(jobs, start=1):
        output = args.output / f"benchmark_job_{job['job_id']:04d}.json"
        if output.exists() and not args.force:
            continue

        t0 = time.perf_counter()
        results = run_job(job, grid, args.device, args.work_dir)
        with open(output.with_suffix(".tmp"), "w") as f:
            json.dump({"metadata": {**metadata, "param_set": job}, "results": results}, f)
        output.with_suffix(".tmp").rename(output)

        n_errors = sum("error" in r for r in results)
        print(
            f"[{n_done}/{len(jobs)}] job {job['job_id']:04d} {job['network_size_name']} "
            f"e{job['num_ensembles']} f{job['folds']} ({job['n_network_params']:,} params x {job['n_networks']}): "
            f"{time.perf_counter() - t0:.1f}s, {n_errors} error(s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
