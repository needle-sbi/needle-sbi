"""Expand `grid.yaml` into the list of jobs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import yaml

from benchmarks.pseudo_model.models import n_parameters


def _log_points(low: float, high: float, n: int) -> List[float]:
    if n == 1:
        return [low]
    return [math.exp(math.log(low) + i * (math.log(high) - math.log(low)) / (n - 1)) for i in range(n)]


def _hidden_dim_for(target: float, n_hidden: int, num_features: int) -> int:
    """Width whose parameter count is closest to `target` at fixed depth (root of the quadratic in h)."""
    a, b, c = n_hidden, num_features + 2 + n_hidden, 1 - target
    return max(2, round((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)))


def _n_hidden_for(target: float, hidden_dim: int, num_features: int) -> int:
    """Depth whose parameter count is closest to `target` at fixed width."""
    return max(1, round((target - (num_features + 2) * hidden_dim - 1) / (hidden_dim * hidden_dim + hidden_dim)))


def load_grid(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def expand(grid: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One `param_set` per job. Keys follow the gitlab-orchestrator benchmark so results stay comparable."""
    num_features = grid["num_features"]
    size = grid["network_size"]
    targets = _log_points(*size["param_range"], size["n_points"])

    networks: List[Dict[str, Any]] = []
    for series in size["series"]:
        seen = set()
        for target in targets:
            if series["type"] == "fixed_n_hidden":
                n_hidden = series["n_hidden"]
                hidden_dim = _hidden_dim_for(target, n_hidden, num_features)
                value = n_hidden
            else:
                hidden_dim = series["hidden_dim"]
                n_hidden = _n_hidden_for(target, hidden_dim, num_features)
                value = hidden_dim
            if (hidden_dim, n_hidden) in seen:
                continue
            seen.add((hidden_dim, n_hidden))
            networks.append(
                {
                    "series_name": series["name_prefix"],
                    "series_type": series["type"],
                    "series_value": value,
                    "hidden_dim": hidden_dim,
                    "n_hidden": n_hidden,
                    "n_network_params": n_parameters(num_features, hidden_dim, n_hidden),
                    "network_size_name": f"{series['name_prefix']}_h{hidden_dim}_n{n_hidden}",
                }
            )

    jobs: List[Dict[str, Any]] = []
    for network in networks:
        for ensembles in grid["n_networks"]["ensembles"]:
            for folds in grid["n_networks"]["folds"]:
                jobs.append(
                    {
                        **network,
                        "num_ensembles": ensembles,
                        "folds": folds,
                        "n_networks": ensembles * folds,
                        "num_features": num_features,
                    }
                )

    # Small jobs first, so a partial run already covers every series.
    jobs.sort(key=lambda job: job["n_networks"] * job["n_network_params"])
    for job_id, job in enumerate(jobs):
        job["job_id"] = job_id

    return jobs
