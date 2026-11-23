"""Plot inference time against number of networks, network size and batch size.

    python -m benchmarks.pseudo_model.plot <spec.json> --output <dir>

The spec names the datasets to draw; each dataset is one or more directories of
``benchmark_job_*.json`` files and the strategies to show from them::

    {"datasets": [{
        "name": "P100",
        "note": "shown under the title",
        "baseline": "estimator_sequential",
        "sources": [{"dir": "p100-v2"}, {"dir": "two-gpus", "rename": {"pseudo_auto_multigpu": "pseudo_auto_2gpu"}}],
        "strategies": [{"key": "estimator_sequential", "label": "Estimator, sequential"}]
    }]}

Directories are relative to the spec file. Written to ``--output``: static PNG grids per dataset and
network series (``<dataset>_<series>_vs_{networks,params,batch}.png``) and one self-contained
``benchmark_explorer.html`` with selectors for every dimension. Result files written by the
gitlab-orchestrator harness are read too (their mean ``total_time`` is used as the call time).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Categorical palette in fixed slot order (validated for colour-vision deficiencies as adjacent pairs).
LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
MARKERS = ["o", "s", "^", "D", "v", "h", "X", "*"]  # a second encoding next to colour
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

Row = Dict[str, Any]


def load_dataset(spec: Dict[str, Any], base: Path) -> List[Row]:
    """One row per (strategy, job, batch size) with the call time in ms."""
    wanted = {strategy["key"] for strategy in spec["strategies"]}
    rows: List[Row] = []

    for source in spec["sources"]:
        rename = source.get("rename", {})
        for path in sorted((base / source["dir"]).glob("benchmark_job_*.json")):
            with open(path) as f:
                content = json.load(f)
            for result in content.get("results", []):
                strategy = rename.get(result.get("strategy"), result.get("strategy"))
                ms = result.get("median_ms", result.get("total_time"))
                if strategy not in wanted or ms is None:
                    continue
                params = result.get("param_set") or content["metadata"]["param_set"]
                rows.append(
                    {
                        "strategy": strategy,
                        "series": params["series_name"],
                        "n_networks": int(params["n_networks"]),
                        "params": int(params["n_network_params"]),
                        "size": f"h={params['hidden_dim']}, n={params['n_hidden']}",
                        "batch": int(result.get("test_size", content["metadata"].get("test_size"))),
                        "ms": float(ms),
                    }
                )

    return rows


def _curve(rows: Sequence[Row], strategy: str, x: str, fixed: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Median call time per x value for one strategy, with the other dimensions held at `fixed`."""
    points: Dict[float, List[float]] = defaultdict(list)
    for row in rows:
        if row["strategy"] == strategy and all(row[key] == value for key, value in fixed.items()):
            points[row[x]].append(row["ms"])
    return sorted((value, statistics.median(times)) for value, times in points.items())


def _pick(values: Sequence[Any], count: int = 3) -> List[Any]:
    """Smallest, middle and largest of the sorted `values`."""
    values = sorted(set(values))
    if len(values) <= count:
        return list(values)
    return [values[0], values[len(values) // 2], values[-1]]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _human(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.3g}M"
    if value >= 1e3:
        return f"{value / 1e3:.3g}k"
    return f"{value:g}"


def draw_grid(
    spec: Dict[str, Any],
    rows: Sequence[Row],
    series: str,
    x: str,
    column: str,
    row_key: str,
    output: Path,
) -> Optional[Path]:
    """A grid of log-log panels: `x` on the horizontal axis, one column per `column` value and one
    row per `row_key` value, one line per strategy.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    labels = {"n_networks": "Number of networks", "params": "Parameters per network", "batch": "Batch size (events)"}
    short = {"n_networks": "{} networks", "params": "{} parameters each", "batch": "batch of {} events"}
    in_series = [row for row in rows if row["series"] == series]
    columns, row_values = _pick([r[column] for r in in_series]), _pick([r[row_key] for r in in_series])
    if not columns or not row_values:
        return None

    figure, axes = plt.subplots(
        len(row_values),
        len(columns),
        figsize=(4.2 * len(columns), 2.9 * len(row_values) + 1.1),
        squeeze=False,
        sharex=True,
        facecolor=SURFACE,
    )
    handles: Dict[str, Any] = {}

    for i, row_value in enumerate(row_values):
        for j, column_value in enumerate(columns):
            axis = axes[i][j]
            axis.set_facecolor(SURFACE)
            for slot, strategy in enumerate(spec["strategies"]):
                curve = _curve(in_series, strategy["key"], x, {column: column_value, row_key: row_value})
                if len(curve) < 2:
                    continue
                (line,) = axis.plot(
                    *zip(*curve),
                    color=LIGHT[slot],
                    linewidth=2,
                    marker=MARKERS[slot],
                    markersize=7,
                    markeredgecolor=SURFACE,
                    markeredgewidth=1.5,
                    solid_capstyle="round",
                )
                handles[strategy["label"]] = line
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.grid(True, which="major", color=GRID, linewidth=0.8)
            axis.grid(False, which="minor")
            axis.tick_params(colors=MUTED, labelsize=9, length=0, which="both")
            for scale_axis, formatter in ((axis.xaxis, _human), (axis.yaxis, lambda value: f"{value:g}")):
                scale_axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
                scale_axis.set_major_formatter(FuncFormatter(lambda value, _, formatter=formatter: formatter(value)))
                scale_axis.set_minor_formatter(NullFormatter())
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                axis.spines[side].set_color(GRID)
            axis.set_title(
                f"{short[column].format(_human(column_value))}, {short[row_key].format(_human(row_value))}",
                fontsize=9.5,
                color=MUTED,
                loc="left",
            )
            if i == len(row_values) - 1:
                axis.set_xlabel(labels[x], fontsize=10, color=INK)
            if j == 0:
                axis.set_ylabel("Time per call (ms)", fontsize=10, color=INK)

    if not handles:
        plt.close(figure)
        return None

    n_columns = min(len(handles), max(2, len(columns)))
    legend_rows = -(-len(handles) // n_columns)
    height = figure.get_figheight()
    header = (0.75 + 0.28 * legend_rows) / height  # title, subtitle and legend, as a fraction of the figure
    figure.text(0.01, 1 - 0.3 / height, spec["name"], fontsize=13, color=INK, fontweight="bold", va="center")
    figure.text(
        0.01,
        1 - 0.58 / height,
        f"Inference time against {labels[x].lower()}, {series} network series. Both axes are logarithmic.",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    figure.legend(
        handles.values(),
        handles.keys(),
        loc="upper left",
        bbox_to_anchor=(0.0, 1 - 0.72 / height),
        ncol=n_columns,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - header))
    path = output / f"{_slug(spec['name'])}_{series}_vs_{'networks' if x == 'n_networks' else x}.png"
    figure.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(figure)
    return path


def write_explorer(datasets: List[Tuple[Dict[str, Any], List[Row]]], output: Path) -> Path:
    """One self-contained interactive page over every dataset."""
    payload = []
    for spec, rows in datasets:
        keys = [strategy["key"] for strategy in spec["strategies"]]
        payload.append(
            {
                "name": spec["name"],
                "note": spec.get("note", ""),
                "baseline": spec.get("baseline"),
                "strategies": spec["strategies"],
                "rows": [
                    [
                        keys.index(r["strategy"]),
                        r["series"],
                        r["n_networks"],
                        r["params"],
                        r["batch"],
                        round(r["ms"], 5),
                        r["size"],
                    ]
                    for r in rows
                ],
            }
        )

    template = (Path(__file__).parent / "explorer_template.html").read_text()
    html = (
        template.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
        .replace("__LIGHT__", json.dumps(LIGHT))
        .replace("__DARK__", json.dumps(DARK))
    )
    path = output / "benchmark_explorer.html"
    path.write_text(html)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-png", action="store_true", help="Only write the interactive page")
    args = parser.parse_args()

    with open(args.spec) as f:
        spec = json.load(f)

    args.output.mkdir(parents=True, exist_ok=True)
    datasets = [(dataset, load_dataset(dataset, args.spec.parent)) for dataset in spec["datasets"]]

    for dataset, rows in datasets:
        print(f"{dataset['name']}: {len(rows)} measurements")
        if args.no_png:
            continue
        for series in sorted({row["series"] for row in rows}):
            for x, column, row_key in (
                ("n_networks", "batch", "params"),
                ("params", "batch", "n_networks"),
                ("batch", "n_networks", "params"),
            ):
                path = draw_grid(dataset, rows, series, x, column, row_key, args.output)
                if path is not None:
                    print(f"  {path.name}")

    print(write_explorer(datasets, args.output))


if __name__ == "__main__":
    main()
