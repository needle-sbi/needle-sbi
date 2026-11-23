"""Write a finished-run directory without training.

Inference speed does not depend on the weight values, so a benchmark run is a resolved
``config.yaml``, one randomly initialised checkpoint per (ensemble, fold) and the
``dag_snapshot.json`` a `MainTask` would have written.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

import omegaconf
import torch

from benchmarks.pseudo_model.models import MLPModule
from needle.api.config import load_config

ESTIMATOR = "bench"
_CONF = Path(__file__).parent / "conf_bench" / "config.yaml"  # not "conf/": that name is git-ignored


def write_run(
    results_path: Path, n_ensembles: int, n_folds: int, num_features: int, hidden_dim: int, n_hidden: int
) -> None:
    results_path.mkdir(parents=True, exist_ok=True)
    config = load_config(_CONF)
    estimator = config.estimators[ESTIMATOR]
    estimator.expands.ensembles.num = n_ensembles
    estimator.expands.folds.num = n_folds
    estimator.model_override.num_features = num_features
    estimator.model_override.hidden_dim = hidden_dim
    estimator.model_override.n_hidden = n_hidden
    config._resolved = True
    omegaconf.OmegaConf.save(config, results_path / "config.yaml", resolve=True)

    snapshot = {}
    for ensemble in range(n_ensembles):
        for fold in range(n_folds):
            directory = results_path / f"est__{ESTIMATOR}/syst__nominal/ensem__{ensemble}/fold__{fold}"
            directory.mkdir(parents=True)
            module = MLPModule(num_features, hidden_dim, n_hidden)
            torch.save({"state_dict": module.state_dict()}, directory / "model.ckpt")
            key = urlencode({"est": ESTIMATOR, "syst": "nominal", "ensem": ensemble, "fold": fold})
            snapshot[key] = str(directory / "model.ckpt")

    with open(results_path / "dag_snapshot.json", "w") as f:
        json.dump(snapshot, f, indent=4, sort_keys=True)
