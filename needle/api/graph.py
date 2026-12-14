"""Reading a finished run back into an explicit graph.

`read_dag` turns `<results_path>/dag_snapshot.json` and `<results_path>/config.yaml` into a `DAG`: one
`EstimatorNode` per trained estimator, each holding its `Leaf` checkpoints in a fixed order together
with the aggregation that combines them. `needle.api.pseudo_model.PseudoModel` compiles this graph
into a single inference module; nothing here loads a checkpoint or touches a device.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qsl, urlencode

from needle.api.config import load_config
from needle.utils.config_schema import AggregationSpec, EstimatorConfig, MainConfig, UncertaintyConfig


@dataclass(frozen=True)
class Leaf:
    """One trained model: an (estimator, systematic, ensemble, fold) combination and its checkpoint."""

    estimator: str
    systematic: str
    ensemble: int
    fold: int
    checkpoint: str

    @property
    def key(self) -> str:
        """The snapshot key of this leaf, as written by `BaseMainTask.snapshot_as_dict`."""
        return urlencode({"est": self.estimator, "syst": self.systematic, "ensem": self.ensemble, "fold": self.fold})


@dataclass
class EstimatorNode:
    """All leaves of one estimator and how they aggregate: folds -> ensembles -> systematics."""

    name: str
    config: EstimatorConfig
    leaves: List[Leaf]
    requires: List[str] = field(default_factory=list)

    @property
    def systematics(self) -> List[str]:
        return list(dict.fromkeys(leaf.systematic for leaf in self.leaves))

    @property
    def shape(self) -> Optional[Tuple[int, int, int]]:
        """``(n_systematics, n_ensembles, n_folds)`` if every systematic has the same ensembles and
        every ensemble the same folds, else None. A rectangular estimator can be aggregated by
        reducing tensor axes instead of walking the tree.
        """
        systematics = self.systematics
        ensembles = sorted({leaf.ensemble for leaf in self.leaves})
        folds = sorted({leaf.fold for leaf in self.leaves})
        expected = [(s, e, f) for s in systematics for e in ensembles for f in folds]

        if [(leaf.systematic, leaf.ensemble, leaf.fold) for leaf in self.leaves] != expected:
            return None

        return len(systematics), len(ensembles), len(folds)

    @property
    def fold_aggregation(self) -> AggregationSpec:
        return self.config.expands.folds.aggregation

    @property
    def ensemble_aggregation(self) -> AggregationSpec:
        return self.config.expands.ensembles.aggregation

    @property
    def systematic_aggregation(self) -> AggregationSpec:
        return self.config.systematic_aggregation

    @property
    def uncertainty(self) -> UncertaintyConfig:
        """The uncertainty method the estimator was trained with. Runs written before the setting
        existed have no such entry in their config and get the default: no method.
        """
        configured = self.config.expands.ensembles.get("uncertainty")
        return UncertaintyConfig(**configured) if configured is not None else UncertaintyConfig()


@dataclass
class DAG:
    """A finished run: its config and every estimator, in dependency order (upstream first)."""

    results_path: Path
    config: MainConfig
    estimators: Dict[str, EstimatorNode]

    @property
    def sinks(self) -> List[str]:
        """Estimators no other estimator requires: the final outputs of the run."""
        required = {name for node in self.estimators.values() for name in node.requires}
        return [name for name in self.estimators if name not in required]

    @property
    def leaves(self) -> List[Leaf]:
        return [leaf for node in self.estimators.values() for leaf in node.leaves]

    def input_models(self, estimator: str) -> Dict[str, str]:
        """The ``{snapshot_key: checkpoint}`` map of every upstream leaf of `estimator`, i.e. what its
        `TrainingTask` passed to the model as ``input_models`` during training.
        """
        return {
            leaf.key: leaf.checkpoint
            for upstream in self.estimators[estimator].requires
            for leaf in self.estimators[upstream].leaves
        }


def _resolve_checkpoint(results_path: Path, leaf_fields: Dict[str, str], recorded: str) -> str:
    """The recorded checkpoint path, or its location under `results_path` if the run directory was
    moved (e.g. copied to another machine) after the snapshot was written.
    """
    if Path(recorded).exists():
        return recorded

    relocated = (
        results_path
        / f"est__{leaf_fields['est']}"
        / f"syst__{leaf_fields['syst']}"
        / f"ensem__{leaf_fields['ensem']}"
        / f"fold__{leaf_fields['fold']}"
        / Path(recorded).name
    )
    return str(relocated) if relocated.exists() else recorded


def _dependency_order(config: MainConfig, names: List[str]) -> List[str]:
    ordered: List[str] = []

    def visit(name: str) -> None:
        if name in ordered:
            return

        for upstream in config.estimators[name].requires or []:
            if upstream in names:
                visit(upstream)

        ordered.append(name)

    for name in names:
        visit(name)

    return ordered


def read_dag(results_path: Union[str, Path], snapshot_file: str = "dag_snapshot.json") -> DAG:
    """Read the snapshot and config of a finished `MainTask` run into a `DAG`.

    Args:
        results_path: The run's results directory, containing `snapshot_file` and ``config.yaml``.
        snapshot_file: Name of the snapshot written by `MainTask`.

    Raises:
        FileNotFoundError: If the snapshot is missing.
        KeyError: If the snapshot names an estimator the config does not define.
    """
    results_path = Path(results_path).resolve()
    snapshot_path = results_path / snapshot_file

    if not snapshot_path.exists():
        raise FileNotFoundError(f"No {snapshot_file} found at {snapshot_path}. Run a MainTask to completion first.")

    with open(snapshot_path) as f:
        flat: Dict[str, str] = json.load(f)

    config = load_config(results_path / "config.yaml")

    leaves: Dict[str, List[Leaf]] = {}
    systematic_order: Dict[str, List[str]] = {}

    for key, recorded in flat.items():
        fields = dict(parse_qsl(key))
        estimator = fields["est"]

        if estimator not in config.estimators:
            raise KeyError(f"Snapshot {snapshot_path} names estimator {estimator!r}, which config.yaml does not define")

        leaves.setdefault(estimator, []).append(
            Leaf(
                estimator=estimator,
                systematic=fields["syst"],
                ensemble=int(fields["ensem"]),
                fold=int(fields["fold"]),
                checkpoint=_resolve_checkpoint(results_path, fields, recorded),
            )
        )
        order = systematic_order.setdefault(estimator, [])
        if fields["syst"] not in order:
            order.append(fields["syst"])

    estimators: Dict[str, EstimatorNode] = {}

    for name in _dependency_order(config, list(leaves)):
        order = systematic_order[name]
        estimators[name] = EstimatorNode(
            name=name,
            config=config.estimators[name],
            leaves=sorted(leaves[name], key=lambda leaf: (order.index(leaf.systematic), leaf.ensemble, leaf.fold)),
            requires=[r for r in (config.estimators[name].requires or []) if r in leaves],
        )

    return DAG(results_path=results_path, config=config, estimators=estimators)


__all__ = [
    "DAG",
    "EstimatorNode",
    "Leaf",
    "read_dag",
]
