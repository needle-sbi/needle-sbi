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
    parser.add_argument("--swag", type=Path, default=None, help="evaluation.json of the run trained with SWAG")
    parser.add_argument("--swag-train-minutes", type=float, default=None)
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

    def at(values: list, size: int) -> float:
        return values[curve["n_networks"].index(size)]

    # --- the uncertainty of the ensemble: the spread between its networks ---
    u = e["uncertainty"]
    macro("SigmaEnsemble", f"{u['mean_sigma']['between']:.3f}")
    macro("RmseMeanLogR", f"{u['rmse_of_mean_log_r']:.3f}")
    macro("PullEnsemble", f"{u['pull']['between']['width_central_68']:.2f}")
    macro("CoverEnsemble", f"{100 * u['pull']['between']['within_1_sigma']:.0f}")
    macro("CoverEnsembleTwo", f"{100 * u['pull']['between']['within_2_sigma']:.0f}")
    for size, name in ((2, "Two"), (10, "Ten"), (100, "Hundred")):
        macro(f"Sigma{name}Low", f"{at(curve['sigma']['p16'], size):.3f}")
        macro(f"Sigma{name}High", f"{at(curve['sigma']['p84'], size):.3f}")
        macro(f"Precision{name}", f"{100 * at(curve['sigma_precision']['median'], size):.0f}")
        macro(f"Pull{name}", f"{at(curve['pull_width']['median'], size):.2f}")
    macro("RmseTenMedian", f"{at(curve['rmse']['median'], 10):.3f}")

    # --- the run trained with SWAG ---
    if args.swag is not None:
        with open(args.swag) as f:
            w = json.load(f)
        wu = w["uncertainty"]
        macro("SwagNetworks", w["n_networks"])
        macro("SwagSamples", w["n_weight_samples"])
        macro("SwagMembers", w["n_networks"] * w["n_weight_samples"])
        macro("SwagTrainMinutes", f"{args.swag_train_minutes:.0f}")
        for key, name in (("weight_samples", "Samples"), ("trained_weights", "Trained"), ("posterior_mean", "Mean")):
            macro(f"SwagRmse{name}", f"{w['rmse_log_r_variants'][key]:.3f}")
        macro("SwagRmseSingle", f"{w['rmse_log_r']['single']:.3f}")
        macro("SwagChi", f"{w['dalitz_chi2_per_bin']['pseudo']:.2f}")
        for key, name in (("std", "Total"), ("within", "Within"), ("between", "Between")):
            macro(f"SwagSigma{name}", f"{wu['mean_sigma'][key]:.3f}")
        for key, name in (("between", "Between"), ("total", "Total")):
            macro(f"SwagPull{name}", f"{wu['pull'][key]['width_central_68']:.2f}")
            macro(f"SwagCover{name}", f"{100 * wu['pull'][key]['within_1_sigma']:.0f}")
            macro(f"SwagCoverTwo{name}", f"{100 * wu['pull'][key]['within_2_sigma']:.0f}")
        rows = [
            f"{float(scale):g} & {v['mean_sigma']:.3f} & {v['width_central_68']:.2f} & "
            f"{100 * v['within_1_sigma']:.0f}\\,\\% & {100 * v['within_2_sigma']:.0f}\\,\\% & "
            f"{v['rmse_of_mean_log_r']:.3f} \\\\"
            for scale, v in w["scale_scan"].items()
        ]
        macro("SwagScaleRows", "\n".join(rows))
        swag_plan = re.sub(r"PseudoModel\(\S*/", "PseudoModel(.../", w["plan"])
        (args.plan or args.evaluation.with_name("plan.txt")).with_name("plan_swag.txt").write_text(swag_plan + "\n")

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
