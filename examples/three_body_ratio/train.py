"""Train the ensemble of the likelihood-ratio walk-through with the NEEDLE orchestrator.

    python train.py --data data/three_body_ratio_train.parquet --results runs/three_body_ratio

`MainTask` fans out to `ensembles x folds` training tasks (100 x 10 = 1000 by default) and writes
`dag_snapshot.json` when all of them have finished. Tasks that already completed are skipped, so an
interrupted run continues where it stopped.

With ``--uncertainty swag`` every training also fits a SWAG posterior over its weights (see
`needle.ml.uncertainty`), which `needle.load` samples; train a few more epochs for it, e.g.
``--epochs 35 --swag-start 15``.

The same run can be started from a shell, with either back end::

    b2luigi run MainTask --config-file conf/config.yaml --results-path runs/three_body_ratio --workers 16
    law run needle.tasks.law.main.MainTask --config-file conf/config.yaml \
        --results-path runs/three_body_ratio --workers 16 --local-scheduler
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="three_body_ratio_train.parquet")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--ensembles", type=int, default=100)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1, help="Training tasks run at the same time")
    parser.add_argument("--accelerator", default="cpu", help="Lightning accelerator of every training task")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs per training (default: the trainer config)")
    parser.add_argument(
        "--uncertainty",
        choices=["swag"],
        default=None,
        help="Uncertainty method every training runs (default: none, a plain ensemble)",
    )
    parser.add_argument("--swag-start", type=int, default=15, help="First epoch SWAG records (counted from 0)")
    parser.add_argument("--swag-lr", type=float, default=2e-4, help="Learning rate held while SWAG records")
    parser.add_argument("--swag-rank", type=int, default=20, help="Deviations SWAG keeps for its covariance")
    parser.add_argument("--samples", type=int, default=20, help="Weight samples needle.load draws per network")
    args = parser.parse_args()

    # One thread per training keeps `--workers` concurrent trainings from competing for cores.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import needle

    overrides = [
        f"estimators.ratio.dataset_override.paths={args.data.resolve()}",
        f"estimators.ratio.expands.ensembles.num={args.ensembles}",
        f"estimators.ratio.expands.folds.num={args.folds}",
        f"estimators.ratio.trainer_override.accelerator={args.accelerator}",
    ]
    if args.epochs is not None:
        overrides.append(f"estimators.ratio.trainer_override.max_epochs={args.epochs}")
    if args.uncertainty == "swag":
        uncertainty = "estimators.ratio.expands.ensembles.uncertainty"
        overrides += [
            f"{uncertainty}.method=swag",
            f"{uncertainty}.samples={args.samples}",
            f"{uncertainty}.options.start_epoch={args.swag_start}",
            f"{uncertainty}.options.lr={args.swag_lr}",
            f"{uncertainty}.options.rank={args.swag_rank}",
        ]

    started = time.perf_counter()
    result = needle.run(
        "MainTask",
        config_file=Path(__file__).parent / "conf" / "config.yaml",
        results_path=str(args.results),
        workers=args.workers,
        params={"hydra_overrides": " ".join(overrides)},
    )
    minutes = (time.perf_counter() - started) / 60
    print(f"{'finished' if result else 'FAILED'} after {minutes:.1f} min: {args.ensembles * args.folds} networks")
    raise SystemExit(0 if result else 1)


if __name__ == "__main__":
    main()
