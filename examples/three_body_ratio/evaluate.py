"""Evaluate the trained ensemble as a pseudo-model and draw the walk-through figures.

    python evaluate.py --results runs/three_body_ratio --test data/three_body_ratio_test.parquet \
        --output figures/

The run is loaded as one model with `needle.load`. Its output is the classifier score ``s(x)``;
the ratio trick turns it into ``r(x) = s / (1 - s)``. Events of hypothesis ``y = 0`` weighted by
``r(x)`` should then be distributed like events of hypothesis ``y = 1``, which is what the figures
check. The exact ratio stored with the test events serves as the reference.

Writes ``closure_marginals``, ``closure_dalitz``, ``ratio_vs_truth``, ``accuracy_vs_networks`` and
``execution_methods`` as PNG and PDF, and ``evaluation.json`` with the numbers quoted in the text.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import awkward as ak
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

import needle  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURFACE, INK, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
COMPONENTS = ("E", "px", "py", "pz")

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def load_events(path: Path, max_events: int) -> Dict[str, np.ndarray]:
    """Four-vectors as a flat ``[N, 12]`` array, labels, the exact log-ratio and derived observables."""
    array = ak.from_parquet(path)[:max_events]
    x = np.stack([ak.to_numpy(array[f"particle_{p}"][c]) for p in (1, 2, 3) for c in COMPONENTS], axis=1)
    p = x.reshape(-1, 3, 4).astype(np.float64)

    def mass2(a: int, b: int) -> np.ndarray:
        total = p[:, a] + p[:, b]
        return total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(axis=1)

    return {
        "x": x.astype(np.float32),
        "label": ak.to_numpy(array.label),
        "log_r_true": ak.to_numpy(array.logp1 - array.logp0),
        "m12": mass2(0, 1),
        "m23": mass2(1, 2),
        "m13": mass2(0, 2),
        "E1": p[:, 0, 0],
    }


def in_batches(function: Callable[[torch.Tensor], torch.Tensor], x: np.ndarray, batch_size: int) -> np.ndarray:
    """Apply `function` to `x` in batches and gather the result on the CPU along the last event axis."""
    outputs = [function(torch.from_numpy(x[i : i + batch_size])).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(outputs, dim=-2).squeeze(-1).numpy()


def log_ratio(score: np.ndarray) -> np.ndarray:
    return needle.log_density_ratio(torch.as_tensor(score)).numpy()


def weighted_hist(values: np.ndarray, weights: np.ndarray, bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bin contents and their statistical errors, normalised to unit sum of weights."""
    total = weights.sum()
    counts, _ = np.histogram(values, bins=bins, weights=weights)
    squares, _ = np.histogram(values, bins=bins, weights=weights**2)
    return counts / total, np.sqrt(squares) / total


def chi2_per_bin(a: np.ndarray, a_err: np.ndarray, b: np.ndarray, b_err: np.ndarray) -> float:
    filled = (a_err > 0) & (b_err > 0)
    return float((((a - b) ** 2) / (a_err**2 + b_err**2))[filled].sum() / filled.sum())


def dalitz_chi2(events: Dict[str, np.ndarray], weights: np.ndarray, target: np.ndarray, bins: int = 40) -> float:
    """Chi-square per bin between the weighted ``y = 0`` events and the ``y = 1`` events on the Dalitz plane."""
    edges = [np.linspace(events[k].min(), events[k].max(), bins + 1) for k in ("m12", "m23")]
    is0, is1 = ~target, target

    def hist(mask: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        counts, _, _ = np.histogram2d(events["m12"][mask], events["m23"][mask], bins=edges, weights=w)
        squares, _, _ = np.histogram2d(events["m12"][mask], events["m23"][mask], bins=edges, weights=w**2)
        return counts / w.sum(), np.sqrt(squares) / w.sum()

    return chi2_per_bin(*hist(is0, weights), *hist(is1, np.ones(is1.sum())))


def save(figure: Any, output: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_marginals(events: Dict[str, np.ndarray], weights: Dict[str, np.ndarray], output: Path) -> None:
    """One-dimensional closure: weighted ``y = 0`` events against ``y = 1`` events."""
    observables = [
        ("m12", r"$m^2_{12}$ [GeV$^2$]"),
        ("m23", r"$m^2_{23}$ [GeV$^2$]"),
        ("m13", r"$m^2_{13}$ [GeV$^2$]"),
        ("E1", r"$E_1$ [GeV]"),
    ]
    is1 = events["label"] == 1
    figure, axes = plt.subplots(
        2, 4, figsize=(15, 5.4), sharex="col", gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06, "wspace": 0.3}
    )

    for column, (key, label) in enumerate(observables):
        values = events[key]
        bins = np.linspace(values.min(), values.max(), 51)
        centres = 0.5 * (bins[1:] + bins[:-1])
        target, target_err = weighted_hist(values[is1], np.ones(is1.sum()), bins)
        source, _ = weighted_hist(values[~is1], np.ones((~is1).sum()), bins)
        learned, learned_err = weighted_hist(values[~is1], weights["pseudo"], bins)
        exact, _ = weighted_hist(values[~is1], weights["true"], bins)

        top, bottom = axes[0][column], axes[1][column]
        top.stairs(source, bins, color=BLUE, linewidth=2, label=r"$p(x\,|\,y=0)$")
        top.stairs(target, bins, color=ORANGE, linewidth=2, label=r"$p(x\,|\,y=1)$")
        top.errorbar(
            centres,
            learned,
            yerr=learned_err,
            fmt="o",
            color=AQUA,
            markersize=3.5,
            linewidth=1,
            label=r"$r(x)\cdot p(x\,|\,y=0)$, pseudo-model",
        )
        top.set_ylabel("Fraction of events per bin" if column == 0 else "")
        top.set_ylim(0, None)

        safe = np.where(target > 0, target, np.nan)
        bottom.axhline(1.0, color=ORANGE, linewidth=2)
        bottom.stairs(source / safe, bins, color=BLUE, linewidth=1.5)
        bottom.stairs(exact / safe, bins, color=MUTED, linewidth=1, label="exact $r(x)$")
        bottom.errorbar(
            centres, learned / safe, yerr=learned_err / safe, fmt="o", color=AQUA, markersize=3, linewidth=1
        )
        bottom.set_ylim(0.5, 1.5)
        bottom.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
        bottom.set_xlabel(label)
        bottom.set_ylabel(r"Ratio to $y=1$" if column == 0 else "")

    handles, labels = axes[0][0].get_legend_handles_labels()
    extra, extra_labels = axes[1][0].get_legend_handles_labels()
    figure.legend(handles + extra, labels + extra_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    save(figure, output, "closure_marginals")


def plot_dalitz(events: Dict[str, np.ndarray], weights: Dict[str, np.ndarray], output: Path) -> None:
    """Dalitz plane of both hypotheses and of the reweighted ``y = 0`` events, and their agreement."""
    is1 = events["label"] == 1
    edges = [np.linspace(events[k].min(), events[k].max(), 61) for k in ("m12", "m23")]

    def hist(mask: np.ndarray, w: np.ndarray) -> np.ndarray:
        counts, _, _ = np.histogram2d(events["m12"][mask], events["m23"][mask], bins=edges, weights=w)
        return counts / w.sum()

    panels = [
        (r"$p(x\,|\,y=0)$", hist(~is1, np.ones((~is1).sum()))),
        (r"$p(x\,|\,y=1)$", hist(is1, np.ones(is1.sum()))),
        (r"$r(x)\cdot p(x\,|\,y=0)$, pseudo-model", hist(~is1, weights["pseudo"])),
    ]
    maximum = max(panel.max() for _, panel in panels)
    figure, axes = plt.subplots(1, 4, figsize=(16.5, 3.9), constrained_layout=True)

    for axis, (title, content) in zip(axes, panels):
        mesh = axis.pcolormesh(edges[0], edges[1], content.T, cmap="Blues", vmin=0, vmax=maximum, rasterized=True)
        axis.set_title(title, fontsize=12, loc="left", color=INK)
        axis.set_xlabel(r"$m^2_{12}$ [GeV$^2$]")
        axis.grid(False)
    axes[0].set_ylabel(r"$m^2_{23}$ [GeV$^2$]")
    figure.colorbar(mesh, ax=axes[2], label="Fraction of events per bin")

    # The agreement is shown on a coarser grid, where the statistical noise per bin is small.
    coarse = [edge[::3] for edge in edges]
    reweighted, _, _ = np.histogram2d(events["m12"][~is1], events["m23"][~is1], bins=coarse, weights=weights["pseudo"])
    reference, _, _ = np.histogram2d(events["m12"][is1], events["m23"][is1], bins=coarse)
    reweighted, reference = reweighted / weights["pseudo"].sum(), reference / is1.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(reference * is1.sum() >= 50, reweighted / reference, np.nan)
    mesh = axes[3].pcolormesh(coarse[0], coarse[1], ratio.T, cmap="RdBu_r", vmin=0.6, vmax=1.4, rasterized=True)
    axes[3].set_title(r"reweighted / $p(x\,|\,y=1)$, bins with $\geq 50$ events", fontsize=12, loc="left", color=INK)
    axes[3].set_xlabel(r"$m^2_{12}$ [GeV$^2$]")
    axes[3].grid(False)
    figure.colorbar(mesh, ax=axes[3], label="Ratio")
    save(figure, output, "closure_dalitz")


def plot_ratio_vs_truth(truth: np.ndarray, estimates: List[Tuple[str, np.ndarray]], output: Path) -> None:
    """Learned against exact log-ratio, event by event."""
    figure, axes = plt.subplots(1, len(estimates), figsize=(5.2 * len(estimates), 4.4), sharey=True)
    limits = (-6.0, 5.0)
    bins = np.linspace(*limits, 111)

    for axis, (title, estimate) in zip(np.atleast_1d(axes), estimates):
        mesh = axis.hist2d(truth, estimate, bins=[bins, bins], cmap="Blues", norm=LogNorm(vmin=1), rasterized=True)[3]
        axis.plot(limits, limits, color=ORANGE, linewidth=1.5)
        rmse = float(np.sqrt(np.mean((estimate - truth) ** 2)))
        axis.set_title(f"{title}\nRMSE of $\\log r$ = {rmse:.3f}", fontsize=12, loc="left", color=INK)
        axis.set_xlabel(r"exact $\log r(x)$")
        axis.grid(False)
    np.atleast_1d(axes)[0].set_ylabel(r"learned $\log r(x)$")
    figure.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02, label="Events")
    save(figure, output, "ratio_vs_truth")


def plot_accuracy_vs_networks(curve: Dict[str, Any], output: Path) -> None:
    """Accuracy of the mean of N networks, for random subsets of the ensemble."""
    counts = np.array(curve["n_networks"])
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"wspace": 0.25})
    for axis, key, label in (
        (axes[0], "rmse", r"RMSE of $\log r(x)$"),
        (axes[1], "chi2", r"Dalitz closure $\chi^2$ per bin"),
    ):
        low, median, high = (np.array(curve[key][q]) for q in ("p16", "median", "p84"))
        axis.fill_between(counts, low, high, color=BLUE, alpha=0.18, linewidth=0)
        axis.plot(counts, median, color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE)
        axis.set_xscale("log")
        axis.set_xlabel("Number of networks averaged")
        axis.set_ylabel(label)
    axes[1].axhline(curve["chi2_true"], color=MUTED, linewidth=1)
    axes[1].annotate(
        "exact $r(x)$", (counts[0], curve["chi2_true"]), xytext=(0, 4), textcoords="offset points", color=MUTED
    )
    save(figure, output, "accuracy_vs_networks")


def plot_methods(timings: Dict[str, Dict[str, float]], device: str, n_networks: int, output: Path) -> None:
    """Time per call of the execution methods on this run."""
    labels = {"sequential": "Serial", "vectorized": "Vectorised", "auto": "Auto"}
    batch_sizes = sorted({int(b) for values in timings.values() for b in values})
    figure, axis = plt.subplots(figsize=(6.4, 3.9))
    for colour, marker, (method, label) in zip((BLUE, ORANGE, AQUA), ("o", "s", "^"), labels.items()):
        if method in timings:
            axis.plot(
                batch_sizes,
                [timings[method][str(b)] for b in batch_sizes],
                color=colour,
                marker=marker,
                linewidth=2,
                markersize=6,
                markeredgecolor=SURFACE,
                label=label,
            )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Batch size (events)")
    axis.set_ylabel("Time per call (ms)")
    axis.set_title(f"{n_networks} networks on {device}", fontsize=12, loc="left", color=INK)
    axis.legend()
    save(figure, output, "execution_methods")


def time_methods(results: Path, device: str, x: np.ndarray, batch_sizes: List[int]) -> Dict[str, Dict[str, float]]:
    """Median time per call (ms) of each execution method, with the input already on the device."""
    timings: Dict[str, Dict[str, float]] = {}
    for method in ("sequential", "vectorized", "auto"):
        model = needle.load(results, device=device, execution=method)  # type: ignore[arg-type]
        timings[method] = {}
        for batch_size in batch_sizes:
            batch = torch.from_numpy(x[:batch_size]).to(device)
            samples = []
            for i in range(7):
                start = time.perf_counter()
                model(batch)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= 2:  # two warm-up calls, which also calibrate "auto"
                    samples.append((time.perf_counter() - start) * 1e3)
            timings[method][str(batch_size)] = float(np.median(samples))
        del model
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="Results directory of the finished run")
    parser.add_argument("--test", type=Path, required=True, help="three_body_ratio_test.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-events", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--subsets", type=int, default=20, help="Random subsets per ensemble size")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    events = load_events(args.test, args.max_events)
    is0 = events["label"] == 0
    rng = np.random.default_rng(0)

    # --- the pseudo-model: one call per batch ---
    model = needle.load(args.results, device=args.device)
    score = in_batches(model, events["x"], args.batch_size)
    print(model.plan)

    # --- every network on its own, to study how the combination behaves ---
    members = in_batches(model.members, events["x"], args.batch_size)  # [systematics, ensembles, folds, events]
    members = members.reshape(-1, members.shape[-1])
    n_networks = len(members)

    truth = events["log_r_true"]
    estimates = {"pseudo": log_ratio(score), "single": log_ratio(members[0])}
    weights = {name: np.exp(value[is0]) for name, value in {**estimates, "true": truth}.items()}
    weights["none"] = np.ones(is0.sum())
    target = events["label"] == 1
    summary: Dict[str, Any] = {
        "n_networks": n_networks,
        "n_test_events": int(len(truth)),
        "plan": model.plan,
        "rmse_log_r": {k: float(np.sqrt(np.mean((v - truth) ** 2))) for k, v in estimates.items()},
        "correlation_log_r": {k: float(np.corrcoef(v, truth)[0, 1]) for k, v in estimates.items()},
        "dalitz_chi2_per_bin": {k: dalitz_chi2(events, w, target) for k, w in weights.items()},
        "effective_sample_fraction": {k: float(w.sum() ** 2 / (w**2).sum() / len(w)) for k, w in weights.items()},
        "member_spread_of_score": float(members.std(axis=0).mean()),
    }

    # --- accuracy against the number of networks averaged ---
    sizes = [n for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if n <= n_networks]
    curve: Dict[str, Any] = {
        "n_networks": sizes,
        "rmse": {},
        "chi2": {},
        "chi2_true": summary["dalitz_chi2_per_bin"]["true"],
    }
    collected: Dict[str, List[List[float]]] = {"rmse": [], "chi2": []}
    for size in sizes:
        rmse, chi2 = [], []
        for _ in range(1 if size == n_networks else args.subsets):
            chosen = rng.choice(n_networks, size=size, replace=False)
            estimate = log_ratio(members[chosen].mean(axis=0))
            rmse.append(float(np.sqrt(np.mean((estimate - truth) ** 2))))
            chi2.append(dalitz_chi2(events, np.exp(estimate[is0]), target))
        collected["rmse"].append(rmse)
        collected["chi2"].append(chi2)
    for key, values in collected.items():
        curve[key] = {
            name: [float(np.percentile(v, q)) for v in values] for name, q in (("p16", 16), ("median", 50), ("p84", 84))
        }
    summary["accuracy_vs_networks"] = curve

    # --- execution methods on this run ---
    del model
    batch_sizes = [b for b in (256, 4096, 65536) if b <= len(events["x"])]
    timings = time_methods(args.results, args.device, events["x"], batch_sizes)
    device_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "CPU"
    summary["time_per_call_ms"] = timings
    summary["device"] = device_name

    plot_marginals(events, weights, args.output)
    plot_dalitz(events, weights, args.output)
    plot_ratio_vs_truth(
        truth,
        [("One network", estimates["single"]), (f"Pseudo-model ({n_networks} networks)", estimates["pseudo"])],
        args.output,
    )
    plot_accuracy_vs_networks(curve, args.output)
    plot_methods(timings, device_name, n_networks, args.output)

    with open(args.output / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("plan", "accuracy_vs_networks")}, indent=2))


if __name__ == "__main__":
    main()
