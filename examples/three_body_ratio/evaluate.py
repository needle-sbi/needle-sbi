"""Evaluate a trained run as a pseudo-model and draw the walk-through figures.

    python evaluate.py --results runs/three_body_ratio --test data/three_body_ratio_test.parquet \
        --output figures/

The run is loaded as one model with `needle.load`. Its output is the classifier score ``s(x)``;
the ratio trick turns it into ``r(x) = s / (1 - s)``. Events of hypothesis ``y = 0`` weighted by
``r(x)`` should then be distributed like events of hypothesis ``y = 1``, which is what the closure
figures check. The exact ratio stored with the test events serves as the reference.

The spread of the networks gives the estimate an uncertainty (`PseudoModel.uncertainty`): the
spread between the trained networks and, for a run trained with an uncertainty method such as SWAG,
the spread of the weight samples of each network. Because the exact ratio is known here, the script
also tests that uncertainty: the pull ``(estimate - exact) / uncertainty`` has unit width if it is
right.

Figures are written as PDF, PNG and SVG:

- ``closure_<observable>``: one per observable, with two ratio panes
- ``closure_dalitz``, ``ratio_vs_truth``
- ``networks``: accuracy of the mean and stability of the uncertainty against the number of networks
- ``uncertainty_pull``, ``uncertainty_calibration``
- ``execution_methods``

and ``evaluation.json`` holds the numbers quoted in the text.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import awkward as ak
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import needle  # noqa: E402

# A muted palette. Identity never rests on colour alone: lines also differ in dash pattern or marker.
BLUE, RED, OCHRE = "#3a6ea5", "#b5523f", "#c29a2e"
INK, GREY, LIGHT, SURFACE = "#1a1a1a", "#6b6b6b", "#c9c9c9", "#ffffff"
COMPONENTS = ("E", "px", "py", "pz")
OBSERVABLES = [
    ("m12", r"$m^2_{12}$ [GeV$^2$]"),
    ("m23", r"$m^2_{23}$ [GeV$^2$]"),
    ("m13", r"$m^2_{13}$ [GeV$^2$]"),
    ("E1", r"$E_1$ [GeV]"),
]
N_BINS = 40
WIDTH = 3.4  # inches: one column of a two-column paper

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.grid": False,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "patch.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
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
    for suffix in ("pdf", "png", "svg"):
        figure.savefig(output / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def spread(per_network_mean: np.ndarray, per_network_var: np.ndarray, n_samples: int) -> Dict[str, np.ndarray]:
    """Mean and uncertainty over networks (axis 0), as `needle.PseudoModel.uncertainty` computes them.

    `per_network_mean` and `per_network_var` are the mean and variance over the weight samples of
    each network; without weight samples the variance is zero and `n_samples` is 1.
    """
    n_networks = len(per_network_mean)
    within2 = per_network_var.mean(axis=0, dtype=np.float64)
    between2 = per_network_mean.var(axis=0, ddof=1, dtype=np.float64) if n_networks > 1 else np.zeros_like(within2)
    if n_networks > 1:
        between2 = np.clip(between2 - within2 / n_samples, 0.0, None)
    return {
        "mean": per_network_mean.mean(axis=0, dtype=np.float64),
        "std": np.sqrt(within2 + between2),
        "within": np.sqrt(within2),
        "between": np.sqrt(between2),
    }


class Members:
    """Everything the figures need from the individual networks, gathered in one pass over the events.

    Attributes:
        score: Mean classifier score of each network over its weight samples, ``[networks, events]``.
        log_r: Mean of ``log r`` of each network over its weight samples, ``[networks, events]``.
        log_r_var: Variance of ``log r`` over the weight samples of each network (zero without samples).
        histograms: Per observable, the histogram of the ``y = 0`` events weighted by ``r(x)`` of every
            network and weight sample, normalised to unit sum, ``[networks, samples, bins]``.
    """

    def __init__(self, model: Any, events: Dict[str, np.ndarray], bins: Dict[str, np.ndarray], batch_size: int):
        device = model.device
        scores, means, variances = [], [], []
        sums: Dict[str, Optional[torch.Tensor]] = {key: None for key in bins}
        totals: Optional[torch.Tensor] = None
        edges = {key: torch.as_tensor(value[1:-1], device=device) for key, value in bins.items()}

        for start in range(0, len(events["x"]), batch_size):
            stop = start + batch_size
            score = model.members(torch.from_numpy(events["x"][start:stop])).squeeze(-1)
            if score.dim() == 4:  # no weight samples: [systematics, ensembles, folds, batch]
                score = score.unsqueeze(-2)
            score = score.flatten(0, 2).double()  # [networks, samples, batch]
            log_r = needle.log_density_ratio(score)

            scores.append(score.mean(dim=1).float().cpu())
            means.append(log_r.mean(dim=1).float().cpu())
            variances.append((log_r.var(dim=1) if log_r.shape[1] > 1 else torch.zeros_like(log_r[:, 0])).float().cpu())

            is0 = torch.from_numpy(events["label"][start:stop] == 0).to(device)
            weights = log_r[..., is0].exp()
            totals = weights.sum(dim=-1) if totals is None else totals + weights.sum(dim=-1)
            for key in bins:
                values = torch.from_numpy(events[key][start:stop]).to(device)[is0]
                index = torch.bucketize(values, edges[key].to(values.dtype))
                partial = torch.zeros(*weights.shape[:2], len(bins[key]) - 1, dtype=weights.dtype, device=device)
                partial.index_add_(2, index, weights)
                sums[key] = partial if sums[key] is None else sums[key] + partial

        assert totals is not None
        self.score = torch.cat(scores, dim=1).numpy()
        self.log_r = torch.cat(means, dim=1).numpy()
        self.log_r_var = torch.cat(variances, dim=1).numpy()
        self.n_networks, self.n_samples = totals.shape
        self.histograms = {
            key: (value / totals[..., None]).cpu().numpy() for key, value in sums.items() if value is not None
        }

    def histogram_spread(self, key: str) -> np.ndarray:
        """Uncertainty of the reweighted histogram of observable `key` from the spread of the networks."""
        histograms = self.histograms[key]
        variance = histograms.var(axis=1, ddof=1) if self.n_samples > 1 else np.zeros_like(histograms[:, 0])
        return spread(histograms.mean(axis=1), variance, self.n_samples)["std"]


def plot_marginal(
    key: str,
    label: str,
    events: Dict[str, np.ndarray],
    weights: Dict[str, np.ndarray],
    bins: np.ndarray,
    model_spread: Optional[np.ndarray],
    output: Path,
) -> None:
    """Closure in one observable: a figure of its own with the distributions and two ratio panes.

    The upper ratio pane shows how different the two hypotheses are. The lower one shows the
    ``y = 0`` events weighted by the learned ``r(x)``, relative to the ``y = 1`` events. The points
    carry no error bars: the grey band around one is the statistical uncertainty of the ratio, so
    points inside it agree with one. The second band is the uncertainty of the estimate from the
    spread of the networks.
    """
    is1 = events["label"] == 1
    values = events[key]
    centres = 0.5 * (bins[1:] + bins[:-1])
    target, target_err = weighted_hist(values[is1], np.ones(is1.sum()), bins)
    source, source_err = weighted_hist(values[~is1], np.ones((~is1).sum()), bins)
    learned, learned_err = weighted_hist(values[~is1], weights["pseudo"], bins)
    exact, _ = weighted_hist(values[~is1], weights["true"], bins)

    figure, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(WIDTH, 4.3), sharex=True, gridspec_kw={"height_ratios": [3, 1.15, 1.15], "hspace": 0.0}
    )
    top.stairs(source, bins, color=BLUE, linewidth=1.0)
    top.stairs(target, bins, color=RED, linewidth=1.0, linestyle=(0, (4, 1.2)))
    top.plot(centres, learned, "o", color=INK, markersize=2.4, markeredgewidth=0)
    top.set_ylabel("Fraction of events per bin")
    top.set_ylim(0, 1.45 * max(source.max(), target.max()))
    top.legend(
        handles=[
            Line2D([], [], color=BLUE, linewidth=1.0, label=r"$p(x\,|\,y=0)$"),
            Line2D([], [], color=RED, linewidth=1.0, linestyle=(0, (4, 1.2)), label=r"$p(x\,|\,y=1)$"),
            Line2D([], [], color=INK, marker="o", markersize=2.4, linestyle="", label=r"$\hat r(x)\,p(x\,|\,y=0)$"),
            Line2D([], [], color=GREY, linewidth=0.8, linestyle=(0, (1, 1)), label=r"exact $r(x)\,p(x\,|\,y=0)$"),
            Patch(facecolor=LIGHT, edgecolor="none", label="statistical uncertainty"),
            *(
                [Patch(facecolor=OCHRE, alpha=0.45, edgecolor="none", label="network uncertainty")]
                if model_spread is not None
                else []
            ),
        ],
        loc="upper center",
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.5,
        borderaxespad=0.4,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(target > 0, target, np.nan)
        relative = {
            "source": np.hypot(source_err / safe, source * target_err / safe**2),
            "learned": np.hypot(learned_err / safe, learned * target_err / safe**2),
        }

    def band(axis: Any, half_width: np.ndarray, **style: Any) -> None:
        axis.fill_between(
            bins,
            1 - np.append(half_width, half_width[-1]),
            1 + np.append(half_width, half_width[-1]),
            step="post",
            linewidth=0,
            **style,
        )

    def limits(axis: Any, deviations: List[np.ndarray], floor: float) -> None:
        populated = target * is1.sum() >= 400  # sparse bins must not set the scale
        largest = max(float(np.nanmax(np.abs(d[populated]))) for d in deviations)
        half = min(max(1.25 * largest, floor), 0.95)
        axis.set_ylim(1 - half, 1 + half)

    band(middle, relative["source"], color=LIGHT)
    middle.axhline(1.0, color=RED, linewidth=0.8, linestyle=(0, (4, 1.2)))
    middle.stairs(source / safe, bins, color=BLUE, linewidth=1.0)
    middle.set_ylabel(r"$\dfrac{p(x|y{=}0)}{p(x|y{=}1)}$", fontsize=8)
    limits(middle, [source / safe - 1], 0.1)

    if model_spread is not None:
        band(bottom, np.hypot(relative["learned"], model_spread / safe), color=OCHRE, alpha=0.45)
    band(bottom, relative["learned"], color=LIGHT)
    bottom.axhline(1.0, color=RED, linewidth=0.8, linestyle=(0, (4, 1.2)))
    bottom.stairs(exact / safe, bins, color=GREY, linewidth=0.8, linestyle=(0, (1, 1)))
    bottom.plot(centres, learned / safe, "o", color=INK, markersize=2.4, markeredgewidth=0)
    bottom.set_ylabel(r"$\dfrac{\hat r\,p(x|y{=}0)}{p(x|y{=}1)}$", fontsize=8)
    bottom.set_xlabel(label)
    bottom.set_xlim(bins[0], bins[-1])
    limits(bottom, [learned / safe - 1, relative["learned"]], 0.04)
    figure.align_ylabels([top, middle, bottom])
    save(figure, output, f"closure_{key}")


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
        (r"$\hat r(x)\,p(x\,|\,y=0)$", hist(~is1, weights["pseudo"])),
    ]
    maximum = max(float(np.percentile(panel[panel > 0], 99.5)) for _, panel in panels)  # single bins must not set it
    figure, axes = plt.subplots(1, 4, figsize=(2 * WIDTH + 0.4, 1.95), constrained_layout=True)

    for axis, (title, content) in zip(axes, panels):
        mesh = axis.pcolormesh(edges[0], edges[1], content.T, cmap="Greys", vmin=0, vmax=maximum, rasterized=True)
        axis.set_title(title, loc="left")
        axis.set_xlabel(r"$m^2_{12}$ [GeV$^2$]")
    axes[0].set_ylabel(r"$m^2_{23}$ [GeV$^2$]")
    figure.colorbar(mesh, ax=axes[2], label="Fraction per bin")

    # The agreement is shown on a coarser grid, where the statistical noise per bin is small.
    coarse = [edge[::3] for edge in edges]
    reweighted, _, _ = np.histogram2d(events["m12"][~is1], events["m23"][~is1], bins=coarse, weights=weights["pseudo"])
    reference, _, _ = np.histogram2d(events["m12"][is1], events["m23"][is1], bins=coarse)
    reweighted, reference = reweighted / weights["pseudo"].sum(), reference / is1.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(reference * is1.sum() >= 50, reweighted / reference, np.nan)
    mesh = axes[3].pcolormesh(coarse[0], coarse[1], ratio.T, cmap="RdBu_r", vmin=0.7, vmax=1.3, rasterized=True)
    axes[3].set_title(r"$\hat r\,p(x|y{=}0)\,/\,p(x|y{=}1)$", loc="left")
    axes[3].set_xlabel(r"$m^2_{12}$ [GeV$^2$]")
    figure.colorbar(mesh, ax=axes[3], label="Ratio")
    save(figure, output, "closure_dalitz")


def plot_ratio_vs_truth(truth: np.ndarray, estimates: List[Tuple[str, np.ndarray]], output: Path) -> None:
    """Learned against exact log-ratio, event by event."""
    figure, axes = plt.subplots(
        1, len(estimates), figsize=(2 * WIDTH, 3.0), sharey=True, constrained_layout=True, squeeze=False
    )
    limits = (-6.0, 5.0)
    bins = np.linspace(*limits, 111)

    for axis, (title, estimate) in zip(axes[0], estimates):
        mesh = axis.hist2d(truth, estimate, bins=[bins, bins], cmap="Greys", norm=LogNorm(vmin=1), rasterized=True)[3]
        axis.plot(limits, limits, color=RED, linewidth=0.8, linestyle=(0, (4, 1.2)))
        rmse = float(np.sqrt(np.mean((estimate - truth) ** 2)))
        axis.set_title(f"{title}: RMSE = {rmse:.3f}", loc="left")
        axis.set_xlabel(r"exact $\log r(x)$")
        axis.set_aspect("equal")
    axes[0][0].set_ylabel(r"learned $\log \hat r(x)$")
    figure.colorbar(mesh, ax=axes, fraction=0.03, pad=0.02, label="Events")
    save(figure, output, "ratio_vs_truth")


def plot_networks(curve: Dict[str, Any], output: Path) -> None:
    """What more networks buy: a slightly better mean, and an uncertainty that becomes well determined."""
    counts = np.array(curve["n_networks"])
    panels = [
        ("rmse", r"RMSE of $\log \hat r$", "(a) accuracy of the mean"),
        ("sigma", r"mean $\hat\sigma(\log \hat r)$", "(b) estimated uncertainty"),
        ("sigma_precision", r"relative precision of $\hat\sigma(x)$", "(c) how well it is known"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(2 * WIDTH + 0.4, 2.3), constrained_layout=True)
    for axis, (key, label, title) in zip(axes, panels):
        low, median, high = (np.array(curve[key][q], dtype=float) for q in ("p16", "median", "p84"))
        valid = np.isfinite(median)
        axis.fill_between(counts[valid], low[valid], high[valid], color=BLUE, alpha=0.25, linewidth=0)
        axis.plot(counts[valid], median[valid], color=BLUE, marker="o", markersize=2.8)
        axis.set_xscale("log")
        axis.set_xlabel("Number of networks")
        axis.set_ylabel(label)
        axis.set_title(title, loc="left")
    axes[1].set_ylim(0, None)
    axes[2].set_yscale("log")
    expected = counts[counts > 1]
    axes[2].plot(expected, 1 / np.sqrt(2 * (expected - 1)), color=GREY, linewidth=0.8, linestyle=(0, (1, 1)))
    axes[2].legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", markersize=2.8, label="measured"),
            Line2D([], [], color=GREY, linewidth=0.8, linestyle=(0, (1, 1)), label=r"$1/\sqrt{2(N-1)}$"),
        ],
        loc="lower left",
    )
    save(figure, output, "networks")


def pull_summary(pull: np.ndarray) -> Dict[str, float]:
    low, high = np.percentile(pull, [15.865, 84.135])
    return {
        "width_rms": float(np.sqrt(np.mean(pull**2))),
        "width_central_68": float(0.5 * (high - low)),
        "within_1_sigma": float(np.mean(np.abs(pull) < 1)),
        "within_2_sigma": float(np.mean(np.abs(pull) < 2)),
    }


def calibration_curve(error: np.ndarray, sigma: np.ndarray, n_bins: int = 25) -> Dict[str, List[float]]:
    """Predicted against observed error in groups of events of similar predicted uncertainty."""
    order = np.argsort(sigma)
    groups = np.array_split(order, n_bins)
    return {
        "predicted": [float(np.sqrt(np.mean(sigma[g] ** 2))) for g in groups],
        "observed": [float(np.sqrt(np.mean(error[g] ** 2))) for g in groups],
    }


def plot_uncertainty(
    pulls: Dict[str, np.ndarray], curves: Dict[str, Dict[str, List[float]]], labels: Dict[str, str], output: Path
) -> None:
    """Does the uncertainty cover the error? Pull distributions and a calibration curve."""
    styles = {"between": (BLUE, "-", "o"), "total": (OCHRE, (0, (4, 1.2)), "s")}
    grid = np.linspace(-6, 6, 241)

    figure, axis = plt.subplots(figsize=(WIDTH, 2.6), constrained_layout=True)
    axis.plot(grid, np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi), color=INK, linewidth=0.8, label="unit Gaussian")
    for key, pull in pulls.items():
        colour, dashes, _ = styles[key]
        axis.hist(
            pull,
            bins=np.linspace(-6, 6, 97),
            density=True,
            histtype="step",
            color=colour,
            linestyle=dashes,
            linewidth=1.0,
        )
    axis.legend(
        handles=[
            Line2D([], [], color=INK, linewidth=0.8, label="unit Gaussian"),
            *(Line2D([], [], color=styles[k][0], linestyle=styles[k][1], label=labels[k]) for k in pulls),
        ],
        loc="upper right",
    )
    axis.set_xlabel(r"pull $(\log \hat r - \log r)\,/\,\hat\sigma$")
    axis.set_ylabel("Density")
    axis.set_xlim(-6, 6)
    axis.set_ylim(0, 0.58)  # room for the legend above the unit Gaussian
    save(figure, output, "uncertainty_pull")

    figure, axis = plt.subplots(figsize=(WIDTH, 2.9), constrained_layout=True)
    everything = [v for curve in curves.values() for values in curve.values() for v in values]
    low, high = 0.7 * min(everything), 1.4 * max(everything)
    axis.plot([low, high], [low, high], color=INK, linewidth=0.8)
    for key, curve in curves.items():
        colour, dashes, marker = styles[key]
        axis.plot(curve["predicted"], curve["observed"], color=colour, linestyle=dashes, marker=marker, markersize=2.6)
    axis.legend(
        handles=[
            Line2D([], [], color=INK, linewidth=0.8, label="calibrated"),
            *(
                Line2D(
                    [],
                    [],
                    color=styles[k][0],
                    linestyle=styles[k][1],
                    marker=styles[k][2],
                    markersize=2.6,
                    label=labels[k],
                )
                for k in curves
            ),
        ],
        loc="lower right",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_xlabel(r"predicted uncertainty $\hat\sigma(\log \hat r)$")
    axis.set_ylabel(r"observed RMS error of $\log \hat r$")
    save(figure, output, "uncertainty_calibration")


def plot_methods(timings: Dict[str, Dict[str, float]], device: str, n_networks: int, output: Path) -> None:
    """Time per call of the execution methods on this run."""
    labels = {"sequential": "Serial", "vectorized": "Vectorised", "auto": "Auto"}
    styles = ((BLUE, "o", "-"), (RED, "s", (0, (4, 1.2))), (OCHRE, "^", (0, (1, 1))))
    batch_sizes = sorted({int(b) for values in timings.values() for b in values})
    figure, axis = plt.subplots(figsize=(WIDTH, 2.6), constrained_layout=True)
    for (colour, marker, dashes), (method, label) in zip(styles, labels.items()):
        if method in timings:
            axis.plot(
                batch_sizes,
                [timings[method][str(b)] for b in batch_sizes],
                color=colour,
                marker=marker,
                linestyle=dashes,
                label=label,
            )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Batch size (events)")
    axis.set_ylabel("Time per call (ms)")
    axis.set_title(f"{n_networks} networks on {device}", loc="left")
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


def networks_curve(
    members: Members, events: Dict[str, np.ndarray], n_subsets: int, chi2_true: float, rng: np.random.Generator
) -> Dict[str, Any]:
    """Accuracy of the mean and stability of the uncertainty for random subsets of the networks."""
    truth, is0, target = events["log_r_true"], events["label"] == 0, events["label"] == 1
    sizes = sorted({n for n in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000) if n < members.n_networks})
    sizes.append(members.n_networks)
    collected: Dict[str, List[List[float]]] = {"rmse": [], "chi2": [], "sigma": [], "pull_width": []}
    probe = slice(0, 20_000)  # events on which the uncertainty of single events is followed
    per_event: List[np.ndarray] = []

    for size in sizes:
        rows: Dict[str, List[float]] = {key: [] for key in collected}
        sigmas: List[np.ndarray] = []
        for _ in range(1 if size == members.n_networks else n_subsets):
            chosen = np.sort(rng.choice(members.n_networks, size=size, replace=False))
            estimate = log_ratio(members.score[chosen].mean(axis=0))
            rows["rmse"].append(float(np.sqrt(np.mean((estimate - truth) ** 2))))
            rows["chi2"].append(dalitz_chi2(events, np.exp(estimate[is0]), target))
            if size > 1 or members.n_samples > 1:
                result = spread(members.log_r[chosen], members.log_r_var[chosen], members.n_samples)
                rows["sigma"].append(float(result["std"].mean()))
                sigmas.append(result["std"][probe])
                rows["pull_width"].append(
                    pull_summary((result["mean"] - truth) / np.clip(result["std"], 1e-12, None))["width_central_68"]
                )
            else:  # one network without weight samples has no spread
                rows["sigma"].append(float("nan"))
                rows["pull_width"].append(float("nan"))
        for key in collected:
            collected[key].append(rows[key])
        per_event.append(np.stack(sigmas) if sigmas else np.full((1, probe.stop), np.nan))

    curve: Dict[str, Any] = {"n_networks": sizes, "chi2_true": chi2_true}
    for key, values in collected.items():
        curve[key] = {
            name: [float(np.percentile(v, q)) for v in values] for name, q in (("p16", 16), ("median", 50), ("p84", 84))
        }
    # How well N networks determine the uncertainty of one event: the scatter of its estimate
    # between subsets, relative to the estimate from all networks; the median over events is
    # quoted. Subsets of more than half of the networks overlap too much to scatter independently.
    reference = np.clip(per_event[-1][0], 1e-12, None)
    precision = [
        float(np.median(values.std(axis=0, ddof=1) / reference))
        if len(values) > 1 and 2 * size <= members.n_networks
        else float("nan")
        for size, values in zip(sizes, per_event)
    ]
    curve["sigma_precision"] = {"p16": precision, "median": precision, "p84": precision}
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="Results directory of the finished run")
    parser.add_argument("--test", type=Path, required=True, help="three_body_ratio_test.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-events", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--subsets", type=int, default=20, help="Random subsets per ensemble size")
    parser.add_argument("--no-timing", action="store_true", help="Skip timing the execution methods")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    events = load_events(args.test, args.max_events)
    is0 = events["label"] == 0
    target = events["label"] == 1
    truth = events["log_r_true"]
    rng = np.random.default_rng(0)
    bins = {key: np.linspace(events[key].min(), events[key].max(), N_BINS + 1) for key, _ in OBSERVABLES}

    # --- the pseudo-model: one call per batch ---
    model = needle.load(args.results, device=args.device)
    score = in_batches(model, events["x"], args.batch_size)
    print(model.plan)

    # --- every network (and weight sample) on its own: the spread is the uncertainty ---
    members = Members(model, events, bins, args.batch_size)
    sampled = members.n_samples > 1
    uncertainty = spread(members.log_r, members.log_r_var, members.n_samples)
    check = model.uncertainty(torch.from_numpy(events["x"][:4096]), transform=needle.log_density_ratio)
    api_difference = float(np.abs(check.std.squeeze(-1).cpu().numpy() - uncertainty["std"][:4096]).max())

    estimates = {"pseudo": log_ratio(score), "single": log_ratio(members.score[0])}
    weights = {name: np.exp(value[is0]) for name, value in {**estimates, "true": truth}.items()}
    weights["none"] = np.ones(is0.sum())
    summary: Dict[str, Any] = {
        "n_networks": members.n_networks,
        "n_weight_samples": members.n_samples if sampled else 0,
        "n_test_events": int(len(truth)),
        "plan": model.plan,
        "rmse_log_r": {k: float(np.sqrt(np.mean((v - truth) ** 2))) for k, v in estimates.items()},
        "correlation_log_r": {k: float(np.corrcoef(v, truth)[0, 1]) for k, v in estimates.items()},
        "dalitz_chi2_per_bin": {k: dalitz_chi2(events, w, target) for k, w in weights.items()},
        "effective_sample_fraction": {k: float(w.sum() ** 2 / (w**2).sum() / len(w)) for k, w in weights.items()},
        "member_spread_of_score": float(members.score.std(axis=0).mean()),
    }

    # --- the uncertainty, and whether it covers the error ---
    error = uncertainty["mean"] - truth
    components = {"between": uncertainty["between"], **({"total": uncertainty["std"]} if sampled else {})}
    pulls = {key: error / np.clip(sigma, 1e-12, None) for key, sigma in components.items()}
    summary["uncertainty"] = {
        "rmse_of_mean_log_r": float(np.sqrt(np.mean(error**2))),
        "mean_sigma": {key: float(uncertainty[key].mean()) for key in ("std", "within", "between")},
        "rms_sigma": {key: float(np.sqrt(np.mean(uncertainty[key] ** 2))) for key in ("std", "within", "between")},
        "pull": {key: pull_summary(pull) for key, pull in pulls.items()},
        "calibration": {key: calibration_curve(error, sigma) for key, sigma in components.items()},
        "largest_difference_to_api": api_difference,
    }

    # --- the same networks read in other ways (runs with a weight posterior only) ---
    del model
    if sampled:
        variants: Dict[str, float] = {"weight_samples": summary["rmse_log_r"]["pseudo"]}
        for name, options in (("trained_weights", {"samples": 0}), ("posterior_mean", {"samples": 1, "scale": 0.0})):
            other = needle.load(args.results, device=args.device, **options)  # type: ignore[arg-type]
            estimate = log_ratio(in_batches(other, events["x"], args.batch_size))
            variants[name] = float(np.sqrt(np.mean((estimate - truth) ** 2)))
            del other
        summary["rmse_log_r_variants"] = variants

        # The covariance scale is the one free number of the posterior: how the pull depends on it.
        subset = {key: value[:50_000] for key, value in events.items()}
        scan: Dict[str, Dict[str, float]] = {}
        for scale in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
            other = needle.load(args.results, device=args.device, scale=scale)
            scaled = Members(other, subset, bins, args.batch_size)
            result = spread(scaled.log_r, scaled.log_r_var, scaled.n_samples)
            pull = (result["mean"] - subset["log_r_true"]) / np.clip(result["std"], 1e-12, None)
            scan[str(scale)] = {
                **pull_summary(pull),
                "mean_sigma": float(result["std"].mean()),
                "rmse_of_mean_log_r": float(np.sqrt(np.mean((result["mean"] - subset["log_r_true"]) ** 2))),
            }
            del other, scaled
        summary["scale_scan"] = scan

    # --- against the number of networks ---
    curve = networks_curve(members, events, args.subsets, summary["dalitz_chi2_per_bin"]["true"], rng)
    summary["accuracy_vs_networks"] = curve

    for key, label in OBSERVABLES:
        model_spread = members.histogram_spread(key) if members.n_networks > 1 or sampled else None
        plot_marginal(key, label, events, weights, bins[key], model_spread, args.output)
    plot_dalitz(events, weights, args.output)
    plot_ratio_vs_truth(
        truth,
        [("One network", estimates["single"]), (f"{members.n_networks} networks", estimates["pseudo"])],
        args.output,
    )
    plot_networks(curve, args.output)
    labels = {"between": "spread between networks", "total": "with weight samples (SWAG)"}
    plot_uncertainty(pulls, summary["uncertainty"]["calibration"], labels, args.output)

    # --- execution methods on this run ---
    if not args.no_timing:
        batch_sizes = [b for b in (256, 4096, 65536) if b <= len(events["x"])]
        timings = time_methods(args.results, args.device, events["x"], batch_sizes)
        device_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "CPU"
        summary["time_per_call_ms"] = timings
        summary["device"] = device_name
        plot_methods(timings, device_name, len(needle.read_dag(args.results).leaves), args.output)

    with open(args.output / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)
    hidden = ("plan", "accuracy_vs_networks")
    printable = {k: v for k, v in summary.items() if k not in hidden}
    printable["uncertainty"] = {k: v for k, v in summary["uncertainty"].items() if k != "calibration"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
