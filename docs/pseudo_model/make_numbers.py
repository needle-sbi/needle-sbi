"""Turn ``evaluation.json`` (written by examples/three_body_ratio/evaluate.py) into LaTeX macros.

    python make_numbers.py <evaluation.json> --train-minutes 215 --workers 20 \\
        --plan sections/plan.txt > sections/numbers.tex

Every number quoted in the walk-through comes from these macros, so the text cannot drift from
the run it describes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--train-minutes", type=float, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--val-loss", type=float, nargs=3, metavar=("MEAN", "STD", "OPTIMAL"), required=True)
    parser.add_argument("--plan", type=Path, default=None, help="Where to write the execution plan listing")
    args = parser.parse_args()

    with open(args.evaluation) as f:
        e = json.load(f)

    def macro(name: str, value: object) -> None:
        print(f"\\newcommand{{\\{name}}}{{{value}}}")

    macro("NNetworks", e["n_networks"])
    macro("ValLossMean", f"{args.val_loss[0]:.4f}")
    macro("ValLossStd", f"{args.val_loss[1]:.4f}")
    macro("ValLossOptimal", f"{args.val_loss[2]:.4f}")
    macro("NTestEvents", f"{e['n_test_events']:,}".replace(",", "\\,"))
    macro("TrainMinutes", f"{args.train_minutes:.0f}")
    macro("TrainHours", f"{args.train_minutes / 60:.1f}")
    macro("TrainWorkers", args.workers)
    macro("TaskMinutes", f"{args.train_minutes * args.workers / e['n_networks']:.1f}")
    macro("EvalDevice", e["device"].replace("_", "\\_"))
    for key, name in (("single", "Single"), ("pseudo", "Pseudo")):
        macro(f"Rmse{name}", f"{e['rmse_log_r'][key]:.3f}")
        macro(f"Corr{name}", f"{e['correlation_log_r'][key]:.3f}")
    for key, name in (("none", "None"), ("single", "Single"), ("pseudo", "Pseudo"), ("true", "True")):
        macro(f"Chi{name}", f"{e['dalitz_chi2_per_bin'][key]:.2f}")
        macro(f"Ess{name}", f"{100 * e['effective_sample_fraction'][key]:.0f}")
    macro("MemberSpread", f"{e['member_spread_of_score']:.4f}")
    curve = e["accuracy_vs_networks"]
    macro("RmseOneMedian", f"{curve['rmse']['median'][0]:.3f}")
    macro("RmseAllMedian", f"{curve['rmse']['median'][-1]:.3f}")

    names = {"sequential": "Serial", "vectorized": "Vectorised", "auto": "Auto"}
    batch_sizes = sorted(int(b) for b in next(iter(e["time_per_call_ms"].values())))
    rows = [
        f"{label} & " + " & ".join(f"{e['time_per_call_ms'][method][str(b)]:.1f}" for b in batch_sizes) + " \\\\"
        for method, label in names.items()
        if method in e["time_per_call_ms"]
    ]
    header = " & ".join(f"{b:,}".replace(",", "\\,") for b in batch_sizes)
    macro("TimingColumns", "l" + "r" * len(batch_sizes))
    macro("TimingHeader", f"Method & {header} \\\\")
    macro("TimingRows", "\n".join(rows))
    fastest = min(e["time_per_call_ms"], key=lambda m: e["time_per_call_ms"][m][str(batch_sizes[-1])])
    macro("TimingLargestBatch", f"{batch_sizes[-1]:,}".replace(",", "\\,"))
    macro("TimingSerialLargest", f"{e['time_per_call_ms']['sequential'][str(batch_sizes[-1])]:.0f}")
    macro("TimingBestLargest", f"{e['time_per_call_ms'][fastest][str(batch_sizes[-1])]:.0f}")
    macro("TimingSerialSmallest", f"{e['time_per_call_ms']['sequential'][str(batch_sizes[0])]:.0f}")
    macro("TimingVectorSmallest", f"{e['time_per_call_ms']['vectorized'][str(batch_sizes[0])]:.1f}")
    # The plan is listed verbatim; the machine-specific results path is shortened.
    plan = re.sub(r"PseudoModel\(\S*/", "PseudoModel(.../", e["plan"])
    (args.evaluation.parent if args.plan is None else args.plan.parent).mkdir(parents=True, exist_ok=True)
    (args.plan or args.evaluation.with_name("plan.txt")).write_text(plan + "\n")


if __name__ == "__main__":
    main()
