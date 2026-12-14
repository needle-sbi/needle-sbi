"""Tests for needle/api/graph.py and needle/api/pseudo_model.py.

A finished run is synthesised without training: `_write_run` saves a resolved `config.yaml`, one
randomly initialised checkpoint per leaf and the `dag_snapshot.json` a `MainTask` would write. The
compiled `PseudoModel` is then checked against the tree-walking `needle.api.eval.Estimator`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import omegaconf
import pytest
import torch
import torch.nn as nn

import needle
from needle.api.eval import Estimator
from needle.api.graph import read_dag
from needle.api.pseudo_model import PseudoModel, _fingerprint, _Group, _ShardedGroup
from needle.ml.uncertainty import CHECKPOINT_KEY, SWAGPosterior
from needle.utils.config_schema import MainConfig
from needle.utils.config_utils import hydra_instantiate, merge_systematic_config


def weighted_by_score(outputs: List[torch.Tensor], metrics: Optional[List[float]] = None, **kwargs: Any) -> Any:
    """A custom aggregator (named by dotted path below): inverse-score weighted mean."""
    stacked = torch.stack(outputs, dim=0)
    weights = torch.tensor([1.0 / m for m in metrics or [1.0] * len(outputs)], dtype=stacked.dtype)
    weights = (weights / weights.sum()).reshape(-1, *([1] * (stacked.dim() - 1)))
    return (stacked * weights).sum(dim=0), stacked.std(dim=0)


def _swag_state(module: torch.nn.Module, n_snapshots: int = 6) -> Dict[str, Any]:
    """A SWAG posterior around the weights of `module`, as if training had moved around them."""
    posterior = SWAGPosterior(rank=4)
    generator = torch.Generator().manual_seed(0)
    for _ in range(n_snapshots):
        posterior.update(
            {
                name: parameter + 0.05 * torch.randn(parameter.shape, generator=generator)
                for name, parameter in module.named_parameters()
            }
        )
    return posterior.state_dict()


def _write_run(
    results_path: Path,
    config: MainConfig,
    drop: Tuple[str, ...] = (),
    with_nominal: bool = False,
) -> Dict[str, str]:
    """Write config, checkpoints and snapshot for every leaf of `config`, except snapshot keys in `drop`.

    Like `BaseEstimatorTask.estimator_config`, a default "nominal" systematic is skipped when other
    systematics are configured, unless `with_nominal` asks for it as a second systematic.
    """
    config._resolved = True
    omegaconf.OmegaConf.save(config, results_path / "config.yaml", resolve=True)
    snapshot: Dict[str, str] = {}
    score = 1.0

    for name, estimator in config.estimators.items():
        systematics = list(estimator.expands.systematics)
        if len(systematics) > 1 and not with_nominal:
            systematics.remove("nominal")

        for systematic in systematics:
            merged = merge_systematic_config(estimator, systematic)

            for ensemble in range(max(1, estimator.expands.ensembles.num)):
                for fold in range(estimator.expands.folds.num):
                    key = f"est={name}&syst={systematic}&ensem={ensemble}&fold={fold}"
                    if key in drop:
                        continue

                    module = hydra_instantiate(merged.model_override, dataset_config=merged.dataset_override)
                    module.configure_model()
                    directory = results_path / f"est__{name}/syst__{systematic}/ensem__{ensemble}/fold__{fold}"
                    directory.mkdir(parents=True)
                    score = score * 0.7 + 0.05 * fold  # distinct, not monotonic in the leaf order
                    checkpoint = {
                        "state_dict": module.state_dict(),
                        "callbacks": {"mc": {"monitor": "val_loss", "best_model_score": torch.tensor(score)}},
                    }
                    if estimator.expands.ensembles.uncertainty.method == "swag":
                        checkpoint[CHECKPOINT_KEY] = {"method": "swag", "state": _swag_state(module)}
                    torch.save(checkpoint, directory / "model.ckpt")
                    snapshot[key] = str(directory / "model.ckpt")

    with open(results_path / "dag_snapshot.json", "w") as f:
        json.dump(snapshot, f, indent=4, sort_keys=True)

    return snapshot


def _n_features(config: MainConfig, estimator: str = "model_A") -> int:
    return len(config.estimators[estimator].dataset_override.features_columns)  # type: ignore[union-attr,arg-type]


@pytest.fixture()
def run_dir(tmp_path: Path, config_factory: Callable[..., MainConfig]) -> Tuple[Path, MainConfig]:
    config = config_factory()
    _write_run(tmp_path, config)
    return tmp_path, config


class TestReadDag:
    def test_estimators_leaves_and_dependencies(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, _ = run_dir
        dag = read_dag(path)
        assert list(dag.estimators) == ["model_A", "model_B"]  # upstream first
        assert dag.sinks == ["model_B"]
        node = dag.estimators["model_A"]
        assert node.shape == (1, 2, 2) and node.systematics == ["up_qcd"]
        assert [(leaf.ensemble, leaf.fold) for leaf in node.leaves] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        assert dag.estimators["model_B"].requires == ["model_A"]
        assert set(dag.input_models("model_B")) == {leaf.key for leaf in node.leaves}
        assert dag.input_models("model_A") == {}

    def test_leaf_key_matches_the_snapshot_key(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, _ = run_dir
        with open(path / "dag_snapshot.json") as f:
            assert {leaf.key for leaf in read_dag(path).leaves} == set(json.load(f))

    def test_ragged_estimator_has_no_shape(self, tmp_path: Path, config_factory: Callable[..., MainConfig]) -> None:
        _write_run(tmp_path, config_factory(), drop=("est=model_A&syst=up_qcd&ensem=1&fold=1",))
        assert read_dag(tmp_path).estimators["model_A"].shape is None

    def test_moved_run_directory_is_relocated(self, run_dir: Tuple[Path, MainConfig], tmp_path: Path) -> None:
        path, _ = run_dir
        moved = tmp_path.parent / f"{tmp_path.name}_moved"
        shutil.move(str(path), str(moved))
        try:
            dag = read_dag(moved)
            assert all(Path(leaf.checkpoint).exists() and str(moved) in leaf.checkpoint for leaf in dag.leaves)
        finally:
            shutil.rmtree(moved)

    def test_missing_snapshot_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="dag_snapshot.json"):
            read_dag(tmp_path)


class TestGroup:
    def test_vmap_and_loop_match_the_individual_models(self) -> None:
        models = [nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).eval() for _ in range(5)]
        x = torch.rand(7, 3)
        expected = torch.stack([m(x) for m in models])
        for execution in ("vectorized", "sequential", "auto"):
            group = _Group(list("abcde"), models, execution, None)  # type: ignore[arg-type]
            assert torch.allclose(group(x), expected, atol=1e-6), execution
        assert torch.allclose(_Group(list("abcde"), models, "vectorized", 2)(x), expected, atol=1e-6)

    def test_differing_buffers_are_batched_per_member(self) -> None:
        models = [nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)).eval() for _ in range(3)]
        for i, model in enumerate(models):
            model[1].running_mean.fill_(float(i))
            model[1].running_var.fill_(1.0 + i)
        x = torch.rand(6, 3)
        expected = torch.stack([m(x) for m in models])
        assert torch.allclose(_Group(list("abc"), models, "auto", None)(x), expected, atol=1e-6)

    def test_auto_falls_back_when_vmap_is_unsupported(self) -> None:
        class Branching(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(3, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.linear(x)
                return out if bool(out.sum() > 0) else -out  # data-dependent control flow

        models = [Branching().eval() for _ in range(3)]
        x = torch.rand(4, 3)
        expected = torch.stack([m(x) for m in models])
        group = _Group(list("abc"), models, "auto", None)
        assert torch.allclose(group(x), expected, atol=1e-6)
        assert group.strategy == "loop"
        with pytest.raises(Exception):
            _Group(list("abc"), models, "vectorized", None)(x)

    def test_several_inputs_are_passed_to_every_member(self) -> None:
        class TwoInputs(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(3, 1)

            def forward(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
                return self.linear(x) * scale

        models = [TwoInputs().eval() for _ in range(3)]
        x, scale = torch.rand(4, 3), torch.rand(4, 1)
        expected = torch.stack([m(x, scale) for m in models])
        assert torch.allclose(_Group(list("abc"), models, "vectorized", None)(x, scale), expected, atol=1e-6)

    def test_auto_calibrates_once_per_batch_size_bucket(self) -> None:
        models = [nn.Linear(3, 2).eval() for _ in range(6)]
        group = _Group(list("abcdef"), models, "auto", None)
        for batch_size in (4, 5, 300):
            x = torch.rand(batch_size, 3)
            expected = torch.stack([m(x) for m in models])
            assert torch.allclose(group(x), expected, atol=1e-6)  # the calibrating call
            assert torch.allclose(group(x), expected, atol=1e-6)  # the cached choice
        assert sorted(group._choices) == [3, 9]  # 4 and 5 share a bucket
        assert all(strategy in ("vmap", "loop") for strategy, _ in group._choices.values())
        assert "batch 4-7" in group.describe()

    def test_loop_members_share_the_stacked_weights(self) -> None:
        models = [nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)).eval() for _ in range(3)]
        models[1][1].running_mean.fill_(2.0)
        group = _Group(list("abc"), models, "sequential", None)
        x = torch.rand(4, 3)
        assert torch.allclose(group(x), torch.stack([m(x) for m in models]), atol=1e-6)
        member = group._members()[1]
        assert member[0].weight.data_ptr() == group._stacked()["0.weight"][1].data_ptr()
        group.double()  # rebuilds the members from the converted stack
        assert group(x.double()).dtype == torch.float64

    def test_vectorized_halves_the_chunk_size_when_out_of_memory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        models = [nn.Linear(3, 2).eval() for _ in range(8)]
        group = _Group([str(i) for i in range(8)], models, "vectorized", None)
        x = torch.rand(4, 3)
        expected = torch.stack([m(x) for m in models])
        real_vmap, attempts = group._vmap, []

        def limited(args: tuple, kwargs: dict, chunk_size: int | None, count: int | None = None) -> torch.Tensor:
            attempts.append(chunk_size)
            if (chunk_size or len(group)) > 2:  # pretend only two members fit at once
                raise torch.OutOfMemoryError("simulated")
            return real_vmap(args, kwargs, chunk_size, count)

        monkeypatch.setattr(group, "_vmap", limited)
        assert torch.allclose(group(x), expected, atol=1e-6)
        assert attempts == [None, 4, 2] and group.chunk_size == 2
        group(x)
        assert attempts[-1] == 2  # the reduced chunk size is remembered

    def test_stacked_weights_follow_the_module(self) -> None:
        group = _Group(["a", "b"], [nn.Linear(3, 2).eval() for _ in range(2)], "auto", None).double()
        assert group(torch.rand(4, 3, dtype=torch.float64)).dtype == torch.float64


def test_fingerprint_separates_models_with_equal_weight_shapes() -> None:
    relu = nn.Sequential(nn.Linear(3, 3), nn.ReLU())
    tanh = nn.Sequential(nn.Linear(3, 3), nn.Tanh())
    assert _fingerprint(relu) != _fingerprint(tanh)
    assert _fingerprint(nn.Dropout(0.1)) != _fingerprint(nn.Dropout(0.2))
    assert _fingerprint(relu) == _fingerprint(nn.Sequential(nn.Linear(3, 3), nn.ReLU()))


class TestPseudoModel:
    @pytest.mark.parametrize("execution", ["auto", "vectorized", "sequential"])
    def test_matches_the_estimator(self, run_dir: Tuple[Path, MainConfig], execution: str) -> None:
        path, config = run_dir
        x = torch.rand(5, _n_features(config))
        reference_mean, reference_std = Estimator(path, "model_A", device="cpu")(x)
        model = needle.load(path, estimator="model_A", device="cpu", execution=execution)
        mean, std = model(x, return_std=True)
        assert torch.allclose(mean, reference_mean, atol=1e-6) and torch.allclose(std, reference_std, atol=1e-6)
        assert torch.equal(model(x), mean)

    def test_default_returns_the_final_estimator_as_one_tensor(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        model = needle.load(path, device="cpu")
        assert model.estimators == ["model_B"]
        out = model(torch.rand(5, _n_features(config, "model_B")))
        assert isinstance(out, torch.Tensor) and out.shape[0] == 5

    def test_identical_architectures_share_one_group_across_estimators(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        model = PseudoModel(path, estimators=["model_A", "model_B"], device="cpu")
        if _n_features(config, "model_A") == _n_features(config, "model_B"):
            assert len(model.groups) == 1 and len(model.groups[0]) == 5  # type: ignore[arg-type]
        assert "group 0" in model.plan and "model_A" in model.plan

    def test_several_estimators_give_a_dict_or_a_root_aggregate(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        if _n_features(config, "model_A") != _n_features(config, "model_B"):
            pytest.skip("estimators take different inputs")
        x = torch.rand(5, _n_features(config))
        both = PseudoModel(path, estimators=["model_A", "model_B"], device="cpu")
        outputs = both(x)
        assert set(outputs) == {"model_A", "model_B"}
        summed = PseudoModel(path, estimators=["model_A", "model_B"], device="cpu", root="sum")(x)
        assert torch.allclose(summed, outputs["model_A"] + outputs["model_B"], atol=1e-6)
        assert torch.allclose(both["model_A"](x), outputs["model_A"])

    def test_members_are_laid_out_by_systematic_ensemble_fold(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        x = torch.rand(5, _n_features(config))
        model = needle.load(path, estimator="model_A", device="cpu")
        members = model.members(x)
        assert members.shape == (1, 2, 2, 5, 1)
        assert torch.allclose(members.mean(dim=2).mean(dim=1).mean(dim=0), model(x), atol=1e-6)
        reference = Estimator(path, "model_A", device="cpu")
        assert torch.allclose(members[0, 1, 0], reference.models["syst=up_qcd&ensem=1&fold=0"](x), atol=1e-6)

    @pytest.mark.parametrize("level", ["folds", "ensembles", "systematic"])
    @pytest.mark.parametrize("method", ["sum", "best"])
    def test_builtin_aggregations_match_the_estimator(
        self, tmp_path: Path, config_factory: Callable[..., MainConfig], level: str, method: str
    ) -> None:
        config = config_factory()
        estimator = config.estimators["model_A"]
        spec = estimator.systematic_aggregation if level == "systematic" else estimator.expands[level].aggregation
        spec.method, spec.metric_key = method, "val_loss"
        _write_run(tmp_path, config, with_nominal=True)
        assert read_dag(tmp_path).estimators["model_A"].shape == (2, 2, 2)
        x = torch.rand(5, _n_features(config))
        reference_mean, reference_std = Estimator(tmp_path, "model_A", device="cpu")(x)
        mean, std = needle.load(tmp_path, estimator="model_A", device="cpu")(x, return_std=True)
        assert torch.allclose(mean, reference_mean, atol=1e-6) and torch.allclose(std, reference_std, atol=1e-6)

    def test_best_without_a_metric_raises(self, tmp_path: Path, config_factory: Callable[..., MainConfig]) -> None:
        config = config_factory()
        config.estimators["model_A"].expands.folds.aggregation.method = "best"
        _write_run(tmp_path, config)
        with pytest.raises(ValueError, match="metric_key"):
            needle.load(tmp_path, estimator="model_A", device="cpu")(torch.rand(2, _n_features(config)))

    def test_ragged_estimator_walks_the_tree(self, tmp_path: Path, config_factory: Callable[..., MainConfig]) -> None:
        config = config_factory()
        _write_run(tmp_path, config, drop=("est=model_A&syst=up_qcd&ensem=1&fold=1",))
        x = torch.rand(5, _n_features(config))
        reference_mean, reference_std = Estimator(tmp_path, "model_A", device="cpu")(x)
        model = needle.load(tmp_path, estimator="model_A", device="cpu")
        mean, std = model(x, return_std=True)
        assert torch.allclose(mean, reference_mean, atol=1e-6) and torch.allclose(std, reference_std, atol=1e-6)
        assert model.members(x).shape == (3, 5, 1) and "tree walk" in model.plan

    def test_custom_aggregator_matches_the_estimator(
        self, tmp_path: Path, config_factory: Callable[..., MainConfig]
    ) -> None:
        config = config_factory()
        spec = config.estimators["model_A"].expands.folds.aggregation
        spec.method, spec.metric_key = "tests.api.test_pseudo_model.weighted_by_score", "val_loss"
        _write_run(tmp_path, config)
        x = torch.rand(5, _n_features(config))
        reference_mean, _ = Estimator(tmp_path, "model_A", device="cpu")(x)
        assert torch.allclose(needle.load(tmp_path, estimator="model_A", device="cpu")(x), reference_mean, atol=1e-6)

    def test_systematics_selection(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        x = torch.rand(3, _n_features(config))
        model = needle.load(path, estimator="model_A", device="cpu")
        assert torch.equal(model(x, systematics=["up_qcd"]), model(x))
        assert torch.equal(model(x, systematics="up_qcd"), model(x))
        with pytest.raises(ValueError, match="typo"):
            model(x, systematics=["up_qcd", "typo"])

    def test_inference_only_behaviour(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        model = needle.load(path, estimator="model_A", device="cpu")
        model.train()
        x = torch.rand(3, _n_features(config), requires_grad=True)
        out = model(x)
        assert not out.requires_grad
        assert all(not module.training for module in model.groups.modules())
        assert model(torch.zeros(0, _n_features(config))).shape == (0, 1)

    @pytest.mark.parametrize("execution", ["auto", "vectorized", "sequential"])
    def test_sharding_over_devices_matches_a_single_device(
        self, run_dir: Tuple[Path, MainConfig], execution: str
    ) -> None:
        path, config = run_dir
        x = torch.rand(5, _n_features(config), requires_grad=True)
        single = needle.load(path, estimator="model_A", device="cpu", execution=execution)
        sharded = needle.load(path, estimator="model_A", devices=["cpu", "cpu", "cpu"], execution=execution)
        group = sharded.groups[0]
        assert isinstance(group, _ShardedGroup) and [len(shard) for shard in group.shards] == [1, 2, 1]
        mean, std = sharded(x, return_std=True)
        reference_mean, reference_std = single(x, return_std=True)
        assert torch.allclose(mean, reference_mean, atol=1e-6) and torch.allclose(std, reference_std, atol=1e-6)
        assert torch.allclose(sharded.members(x), single.members(x), atol=1e-6)  # member order is kept
        assert not mean.requires_grad  # worker threads also run without gradients
        assert "cpu: 2 via" in sharded.plan
        assert torch.allclose(sharded["model_A"](x), reference_mean, atol=1e-6)  # views survive the thread pool

    def test_more_devices_than_members_uses_fewer_shards(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        model = needle.load(path, estimator="model_B", devices=["cpu"] * 4)  # model_B has a single leaf
        assert isinstance(model.groups[0], _Group)
        assert model(torch.rand(2, _n_features(config, "model_B"))).shape[0] == 2

    def test_unknown_names_raise(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, _ = run_dir
        with pytest.raises(KeyError, match="nope"):
            needle.load(path, estimator="nope")
        with pytest.raises(ValueError, match="execution"):
            needle.load(path, execution="threaded")  # type: ignore[arg-type]


SWAG_OVERRIDES = [
    "estimators.model_A.expands.ensembles.uncertainty.method=swag",
    "estimators.model_A.expands.ensembles.uncertainty.samples=5",
]


@pytest.fixture()
def swag_run(tmp_path: Path, config_factory: Callable[..., MainConfig]) -> Tuple[Path, MainConfig]:
    config = config_factory(SWAG_OVERRIDES)
    _write_run(tmp_path, config)
    return tmp_path, config


class TestWeightSamples:
    def test_samples_add_an_axis_and_are_averaged_per_leaf(self, swag_run: Tuple[Path, MainConfig]) -> None:
        path, config = swag_run
        model = PseudoModel(path, estimators="model_A", device="cpu")
        x = torch.randn(4, 3, _n_features(config))

        members = model.members(x)
        assert members.shape[:4] == (1, 2, 2, 5)  # [systematic, ensemble, fold, sample]
        assert "x 5 weight samples (swag)" in model.plan
        assert len(model.groups) == 1 and len(model.groups[0]) == 20  # samples are ordinary group members
        assert torch.allclose(model(x), members.mean(dim=(0, 1, 2, 3)), atol=1e-6)

    @pytest.mark.parametrize("execution", ["sequential", "vectorized"])
    def test_execution_methods_agree(self, swag_run: Tuple[Path, MainConfig], execution: str) -> None:
        path, config = swag_run
        x = torch.randn(4, 3, _n_features(config))
        reference = PseudoModel(path, estimators="model_A", device="cpu", execution="sequential").members(x)
        assert torch.allclose(
            PseudoModel(path, estimators="model_A", device="cpu", execution=execution).members(x), reference, atol=1e-5
        )

    def test_samples_are_reproducible_per_seed(self, swag_run: Tuple[Path, MainConfig]) -> None:
        path, config = swag_run
        x = torch.randn(4, 3, _n_features(config))
        first = PseudoModel(path, estimators="model_A", device="cpu", seed=1).members(x)
        assert torch.equal(first, PseudoModel(path, estimators="model_A", device="cpu", seed=1).members(x))
        assert not torch.equal(first, PseudoModel(path, estimators="model_A", device="cpu", seed=2).members(x))

    def test_zero_samples_or_zero_scale_give_the_trained_weights(self, swag_run: Tuple[Path, MainConfig]) -> None:
        path, config = swag_run
        x = torch.randn(4, 3, _n_features(config))
        trained = PseudoModel(path, estimators="model_A", device="cpu", samples=0)
        sampled = PseudoModel(path, estimators="model_A", device="cpu")
        assert trained.members(x).shape[:3] == (1, 2, 2)
        assert trained.members(x).dim() == sampled.members(x).dim() - 1  # no sample axis

        # With scale 0 every sample is the SWAG mean: no spread within a network.
        at_mean = PseudoModel(path, estimators="model_A", device="cpu", scale=0.0).uncertainty(x)
        assert torch.allclose(at_mean.within, torch.zeros_like(at_mean.within), atol=1e-6)

    def test_uncertainty_decomposes_into_within_and_between(self, swag_run: Tuple[Path, MainConfig]) -> None:
        path, config = swag_run
        model = PseudoModel(path, estimators="model_A", device="cpu", samples=8)
        x = torch.randn(4, 3, _n_features(config))

        members = model.members(x).flatten(0, 2)  # [network, sample, ...]
        result = model.uncertainty(x)
        within2 = members.var(dim=1).mean(dim=0)
        between2 = (members.mean(dim=1).var(dim=0) - within2 / 8).clamp_min(0)
        assert torch.allclose(result.mean, members.mean(dim=(0, 1)), atol=1e-6)
        assert torch.allclose(result.within, within2.sqrt(), atol=1e-6)
        assert torch.allclose(result.between, between2.sqrt(), atol=1e-6)
        assert torch.allclose(result.std, (within2 + between2).sqrt(), atol=1e-6)
        assert bool((result.within > 0).all())

        doubled = model.uncertainty(x, transform=lambda y: 2 * y)
        assert torch.allclose(doubled.std, 2 * result.std, atol=1e-5)

    def test_uncertainty_without_samples_is_the_spread_between_networks(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        model = PseudoModel(path, estimators="model_A", device="cpu")
        x = torch.randn(4, 3, _n_features(config))
        result = model.uncertainty(x)
        members = model.members(x).flatten(0, 2)
        assert torch.allclose(result.std, members.std(dim=0), atol=1e-6)
        assert torch.equal(result.within, torch.zeros_like(result.within))

    def test_samples_without_a_posterior_raise(self, run_dir: Tuple[Path, MainConfig]) -> None:
        with pytest.raises(ValueError, match="needs a weight posterior"):
            PseudoModel(run_dir[0], estimators="model_A", device="cpu", samples=3)
        with pytest.raises(ValueError, match="must not be negative"):
            PseudoModel(run_dir[0], estimators="model_A", device="cpu", samples=-1)

    def test_run_written_before_the_setting_existed_loads(self, run_dir: Tuple[Path, MainConfig]) -> None:
        path, config = run_dir
        saved = omegaconf.OmegaConf.load(path / "config.yaml")
        for estimator in saved.estimators.values():
            del estimator.expands.ensembles["uncertainty"]
        omegaconf.OmegaConf.save(saved, path / "config.yaml")

        model = PseudoModel(path, estimators="model_A", device="cpu")
        assert read_dag(path).estimators["model_A"].uncertainty.method is None
        assert model.members(torch.randn(4, 3, _n_features(config))).shape[:3] == (1, 2, 2)
