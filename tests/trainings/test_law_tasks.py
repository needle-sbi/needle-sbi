"""Tests for the law workflow backend.

Verifies task DAG structure, output paths, parameter handling, and downstream
branching without executing actual pipeline runs (no training, no file I/O).
Mirrors ``tests/trainings/test_b2luigi_tasks.py`` for the law backend.

All tests are marked ``@pytest.mark.law`` and excluded from the default test
run (see ``pyproject.toml`` ``addopts``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import law
import luigi
import omegaconf
import pytest

from needle.tasks.law.downstream import DownstreamTask
from needle.tasks.law.ensemble import EnsembleTask
from needle.tasks.law.estimator import EstimatorTask
from needle.tasks.law.fold import FoldTask
from needle.tasks.law.main import MainTask
from needle.tasks.law.systematic import SystematicTask
from needle.tasks.law.training import TrainingTask
from needle.tasks.law.workflows import HTCondorWorkflow, SlurmWorkflow
from needle.tasks.law.workflows.common import add_workflow_settings_from_cfg
from needle.utils.config_schema import (
    DownstreamTaskConfig,
    EstimatorConfig,
    ExpansionConfig,
    MainConfig,
    SystematicConfig,
)
from tests.conftest import MainConfigFactory

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_config(config: MainConfig, tmp_path: Path) -> Path:
    """Persist a MainConfig to a YAML file and return its path."""
    config._resolved = True
    config_file = tmp_path / "config.yaml"
    omegaconf.OmegaConf.save(config, config_file, resolve=True)
    return config_file


# ---------------------------------------------------------------------------
# FoldTask — marker wrapper
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawFoldTask:
    def test_output_is_done_marker(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        fold = FoldTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=2,
            results_path=str(tmp_path),
        )

        out = fold.output()
        assert isinstance(out, law.LocalFileTarget)
        assert Path(out.path).name == ".done"
        assert f"est__{estimator_name}" in out.path
        assert "syst__nominal" in out.path
        assert "ensem__0" in out.path
        assert "fold__2" in out.path

    def test_requires_returns_single_training_task(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        fold = FoldTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
        )
        deps = fold.requires()
        assert len(deps) == 1
        assert isinstance(deps[0], TrainingTask)

    def test_training_task_class_returns_law_training(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        fold = FoldTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
        )
        assert fold._training_task_class() is TrainingTask


# ---------------------------------------------------------------------------
# TrainingTask — the only law workflow leaf
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawTrainingTask:
    # branch=0 is required: without it the task is the workflow root (branch=-1) and
    # output() returns a TargetCollection instead of the plain per-branch dict.
    def test_output_paths(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=2,
            results_path=str(tmp_path),
            branch=0,
        )

        out = task.output()

        assert "ckpt" in out
        assert "model_config" in out
        assert "input_models" in out

        ckpt_path = Path(out["ckpt"].path)
        assert ckpt_path.name == "model.ckpt"
        assert f"est__{estimator_name}" in str(ckpt_path)
        assert "syst__nominal" in str(ckpt_path)
        assert "ensem__0" in str(ckpt_path)
        assert "fold__2" in str(ckpt_path)

    def test_output_as_dict_unwraps_plain_dict(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
            branch=0,
        )
        out = task.output()
        assert TrainingTask.output_as_dict(out) is out

    def test_mlflow_logging_can_be_disabled(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(["mlflow_logging=false"]), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
            branch=0,
        )
        assert task.mlflow_logger is False

    def test_mlflow_logger_logs_to_one_study_experiment_with_run_tags(
        self, config_factory: MainConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=1,
            fold_index=2,
            results_path=str(tmp_path),
            branch=0,
        )
        mlflow_logger = task.mlflow_logger
        assert mlflow_logger
        mlflow_logger.log_metrics({"loss": 1.0})

        run = mlflow_logger.experiment.get_run(mlflow_logger.run_id)
        experiment = mlflow_logger.experiment.get_experiment(run.info.experiment_id)
        assert (tmp_path / "metrics" / "mlflow.db").is_file()
        assert experiment.name == str(tmp_path)
        assert run.info.run_name == f"est={estimator_name}&syst=nominal&ens=1&fold=2"
        assert {k: run.data.tags[k] for k in ("est", "syst", "ens", "fold")} == {
            "est": estimator_name,
            "syst": "nominal",
            "ens": "1",
            "fold": "2",
        }

    def test_create_branch_map_is_single_branch(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
        )
        assert task.create_branch_map() == {0: None}

    def test_estimator_task_class_returns_law_estimator(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            fold_index=0,
            results_path=str(tmp_path),
        )
        assert task._estimator_task_class() is EstimatorTask

    def test_single_mode_writes_flat_output(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            results_path=str(tmp_path),
            single=True,
            branch=0,
        )
        out = task.output()

        assert Path(out["ckpt"].path) == tmp_path / "model.ckpt"
        assert Path(out["model_config"].path) == tmp_path / "model_config.yaml"
        assert Path(out["input_models"].path) == tmp_path / "input_models.json"

    def test_single_mode_ignores_requires(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        # model_B declares `requires: ["model_A"]` in tests/conf_tests/config.yaml.
        task = TrainingTask(
            config_file=config_file,
            estimator="model_B",
            results_path=str(tmp_path),
            single=True,
            branch=0,
        )
        assert task.requires() == []

    def test_resources_merges_estimator_and_systematic(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="jec_up",
            results_path=str(tmp_path),
            branch=0,
        )
        task.config = MainConfig(
            estimators={
                estimator_name: EstimatorConfig(
                    resources={"RequestMemory": 2048, "RequestCpus": 1},
                    expands=ExpansionConfig(
                        systematics={"jec_up": SystematicConfig(resources={"RequestMemory": 8192})}
                    ),
                )
            }
        )
        assert task.batch_resources == {"RequestMemory": 8192, "RequestCpus": 1}

    def test_batch_resources_does_not_shadow_luigi_task_resources(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        """Regression test: ``luigi.Task.resources`` is reserved for the scheduler's own
        resource-pool accounting (see ``luigi.scheduler.Scheduler._has_resources``), which caps
        any resource name not explicitly configured in a global ``[resources]`` section at 1
        unit. If batch resource requests like ``RequestMemory: 8192`` ever leaked into that
        attribute again, the task would never be scheduled and any worker (``law run``) would
        hang forever at "Running Worker ...".
        """
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="jec_up",
            results_path=str(tmp_path),
            branch=0,
        )
        task.config = MainConfig(
            estimators={
                estimator_name: EstimatorConfig(
                    resources={"RequestMemory": 2048, "RequestCpus": 1},
                    expands=ExpansionConfig(
                        systematics={"jec_up": SystematicConfig(resources={"RequestMemory": 8192})}
                    ),
                )
            }
        )
        assert task.resources == {}

    def test_resources_defaults_to_empty_dict(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        task = TrainingTask(
            config_file=config_file,
            estimator=estimator_name,
            results_path=str(tmp_path),
            branch=0,
        )
        task.config = MainConfig(estimators={estimator_name: EstimatorConfig()})
        assert task.batch_resources == {}


# ---------------------------------------------------------------------------
# EnsembleTask
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawEnsembleTask:
    def test_requires_creates_fold_tasks(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]
        config = config_factory()
        n_folds = config.estimators[estimator_name].expands.folds.num

        ensemble = EnsembleTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=0,
            results_path=str(tmp_path),
        )
        deps = ensemble.requires()

        assert len(deps) == n_folds
        assert all(isinstance(d, FoldTask) for d in deps)
        assert [d.fold_index for d in deps] == list(range(n_folds))

    def test_output_is_done_marker(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        ensemble = EnsembleTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            ensemble=1,
            results_path=str(tmp_path),
        )
        out = ensemble.output()
        assert isinstance(out, law.LocalFileTarget)
        assert Path(out.path).name == ".done"
        assert "ensem__1" in out.path


# ---------------------------------------------------------------------------
# SystematicTask
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawSystematicTask:
    def test_requires_creates_ensemble_tasks(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]
        config = config_factory()
        num_ensembles = max(1, config.estimators[estimator_name].expands.ensembles.num or 1)

        syst = SystematicTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            results_path=str(tmp_path),
        )
        deps = syst.requires()

        assert len(deps) == num_ensembles
        assert all(isinstance(d, EnsembleTask) for d in deps)

    def test_output_is_done_marker(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        syst = SystematicTask(
            config_file=config_file,
            estimator=estimator_name,
            systematic="nominal",
            results_path=str(tmp_path),
        )
        out = syst.output()
        assert isinstance(out, law.LocalFileTarget)
        assert Path(out.path).name == ".done"
        assert "syst__nominal" in out.path


# ---------------------------------------------------------------------------
# EstimatorTask
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawEstimatorTask:
    def test_requires_creates_systematic_tasks(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        est = EstimatorTask(
            config_file=config_file,
            estimator=estimator_name,
            results_path=str(tmp_path),
        )
        deps = est.requires()

        assert len(deps) >= 1
        assert all(isinstance(d, SystematicTask) for d in deps)

    def test_output_is_done_marker(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        estimator_name = list(config_factory().estimators.keys())[0]

        est = EstimatorTask(
            config_file=config_file,
            estimator=estimator_name,
            results_path=str(tmp_path),
        )
        out = est.output()
        assert isinstance(out, law.LocalFileTarget)
        assert Path(out.path).name == ".done"
        assert f"est__{estimator_name}" in out.path


# ---------------------------------------------------------------------------
# MainTask — entry point + snapshot writer
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawMainTask:
    def test_output_is_dag_snapshot(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)

        main = MainTask(
            config_file=config_file,
            results_path=str(tmp_path),
        )
        out = main.output()
        assert isinstance(out["dag_snapshot"], law.LocalFileTarget)
        assert Path(out["dag_snapshot"].path).name == "dag_snapshot.json"

    def test_complete_follows_snapshot_existence(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        main = MainTask(
            config_file=config_file,
            results_path=str(tmp_path),
        )

        assert main.complete() is False
        Path(main.output()["dag_snapshot"].path).write_text("{}")
        assert main.complete() is True

    def test_requires_creates_estimator_tasks(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        config = config_factory()
        n_estimators = len(config.estimators)

        main = MainTask(
            config_file=config_file,
            results_path=str(tmp_path),
        )
        deps = main.requires()

        assert len(deps) == n_estimators
        assert all(isinstance(d, EstimatorTask) for d in deps)

    def test_estimator_names_match_config(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        config = config_factory()
        expected_names = set(config.estimators.keys())

        main = MainTask(
            config_file=config_file,
            results_path=str(tmp_path),
        )
        actual_names = {d.estimator for d in main.requires()}
        assert actual_names == expected_names

    def test_requires_initialises_mlflow_store(
        self, config_factory: MainConfigFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression for #34: the store must exist before parallel TrainingTasks open it."""
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        config_file = _write_config(config_factory(), tmp_path)
        results_path = tmp_path / "runs" / "new_run"

        MainTask(config_file=config_file, results_path=str(results_path)).requires()

        assert (results_path / "metrics" / "mlflow.db").is_file()

    def test_requires_skips_mlflow_store_when_logging_disabled(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(["mlflow_logging=false"]), tmp_path)
        results_path = tmp_path / "runs" / "new_run"

        MainTask(config_file=config_file, results_path=str(results_path)).requires()

        assert results_path.is_dir()
        assert not (results_path / "metrics").exists()


# ---------------------------------------------------------------------------
# DownstreamTask branching
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawDownstreamListing:
    """``--print-status`` lists the configured downstream tasks (issue #34)."""

    _DOWNSTREAM = {
        "histogram": DownstreamTaskConfig(description="Makes histograms", args={"_target_": "some.module.Task"}),
        "plot": DownstreamTaskConfig(
            description="Makes the plots", requires=["histogram"], args={"_target_": "some.module.Plot"}
        ),
    }

    def test_main_task_print_status_lists_downstream_tasks(
        self, config_factory: MainConfigFactory, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        # A separate results dir, so there is no cached config.yaml to compare the edited config against.
        main = MainTask(config_file=config_file, results_path=str(tmp_path / "runs"))
        main.config.downstream_tasks = self._DOWNSTREAM

        main._print_status(("0",))
        out = capsys.readouterr().out

        assert "MainTask" in out  # law's own status tree is still printed first
        assert "DownstreamTask()  run one with `--downstream <name>`" in out
        assert "Makes histograms" in out
        assert "Makes the plots" in out
        assert "└── histogram" in out

    def test_downstream_task_print_status_lists_downstream_tasks(
        self, config_factory: MainConfigFactory, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        dt = DownstreamTask(config_file=config_file, downstream="histogram", results_path=str(tmp_path))
        dt.config = MainConfig(downstream_tasks=self._DOWNSTREAM)

        # Only the listing is under test here; law's tree would instantiate the wrapped tasks.
        with patch("law.Task._print_status", return_value=False):
            dt._print_status(("0",))

        assert "Makes the plots" in capsys.readouterr().out

    def test_unknown_downstream_name_lists_available_tasks(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)
        dt = DownstreamTask(config_file=config_file, downstream="histgram", results_path=str(tmp_path))
        dt.config = MainConfig(downstream_tasks=self._DOWNSTREAM)

        with pytest.raises(ValueError, match="Unknown downstream task 'histgram'") as excinfo:
            _ = dt.downstream_config
        assert "Makes histograms" in str(excinfo.value)

    def test_missing_downstream_parameter_lists_available_tasks(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config = config_factory()
        config.downstream_tasks = self._DOWNSTREAM
        config_file = _write_config(config, tmp_path)

        with pytest.raises(luigi.parameter.MissingParameterException) as excinfo:
            DownstreamTask(config_file=config_file, results_path=str(tmp_path))

        assert "requires the 'downstream' parameter to be set" in str(excinfo.value)
        assert "Makes the plots" in str(excinfo.value)


@pytest.mark.law
class TestLawDownstreamTaskBranching:
    def test_no_expansion_yields_single_default_branch(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = _write_config(config_factory(), tmp_path)

        dt = DownstreamTask(
            config_file=config_file,
            downstream="my_task",
            results_path=str(tmp_path),
        )
        dt.config = MainConfig(
            downstream_tasks={"my_task": DownstreamTaskConfig(args={"_target_": "some.module.Task"})}
        )
        branch_map = dt.create_branch_map()
        assert list(branch_map.keys()) == [0]
        assert branch_map[0].name == "default"
        assert branch_map[0].parameters == {}

    def test_expansion_creates_one_branch_per_combination(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)

        dt = DownstreamTask(
            config_file=config_file,
            downstream="my_task",
            results_path=str(tmp_path),
        )
        dt.config = MainConfig(
            downstream_tasks={
                "my_task": DownstreamTaskConfig(
                    args={"_target_": "some.module.Task"},
                    expands={"num_jets": [1, 2]},
                )
            }
        )
        branch_map = dt.create_branch_map()
        assert len(branch_map) == 2
        assert {b.parameters["num_jets"] for b in branch_map.values()} == {1, 2}

    def test_requires_without_downstream_deps_needs_main_task(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)

        # branch=0 makes this a branch instance so `requires()` resolves to
        # DownstreamTask's own override rather than law's workflow-root branch expansion.
        dt = DownstreamTask(
            config_file=config_file,
            downstream="my_task",
            results_path=str(tmp_path),
            branch=0,
        )
        dt.config = MainConfig(
            downstream_tasks={"my_task": DownstreamTaskConfig(args={"_target_": "some.module.Task"})}
        )
        deps = dt.requires()
        assert "main" in deps
        assert isinstance(deps["main"], MainTask)

    def test_requires_with_downstream_deps_chains_to_other_downstream_tasks(
        self, config_factory: MainConfigFactory, tmp_path: Path
    ) -> None:
        config_file = _write_config(config_factory(), tmp_path)

        dt = DownstreamTask(
            config_file=config_file,
            downstream="my_task",
            results_path=str(tmp_path),
            branch=0,
        )
        dt.config = MainConfig(
            results_path_downstream="runs/downstream",
            downstream_tasks={
                "my_task": DownstreamTaskConfig(args={"_target_": "some.module.Task"}, requires=["upstream_task"]),
                "upstream_task": DownstreamTaskConfig(args={"_target_": "some.module.Other"}),
            },
        )
        deps = dt.requires()
        assert "upstream_task" in deps
        assert isinstance(deps["upstream_task"], DownstreamTask)
        assert deps["upstream_task"].downstream == "upstream_task"
        # The chained task must keep the training root so it finds the main DAG's snapshot.
        assert deps["upstream_task"].results_path == str(tmp_path)
        assert Path(deps["upstream_task"].snapshot_path) == tmp_path / "dag_snapshot.json"


# ---------------------------------------------------------------------------
# Backend isolation: TrainingTask is the only law workflow task
# ---------------------------------------------------------------------------


@pytest.mark.law
class TestLawBackendIsolation:
    def test_fold_task_has_no_create_branch_map(self) -> None:
        """FoldTask is a plain marker wrapper — no law workflow attributes."""
        assert not hasattr(FoldTask, "create_branch_map")

    def test_fold_task_is_not_local_workflow(self) -> None:
        assert not issubclass(FoldTask, law.LocalWorkflow)

    def test_fold_task_is_plain_law_task(self) -> None:
        assert issubclass(FoldTask, law.Task)

    def test_training_task_is_local_workflow(self) -> None:
        assert issubclass(TrainingTask, law.LocalWorkflow)

    def test_training_task_is_not_b2luigi_task(self) -> None:
        try:
            import b2luigi

            assert not issubclass(TrainingTask, b2luigi.Task)
        except ImportError:
            pass

    def test_downstream_task_supports_htcondor_and_slurm(self) -> None:
        """DownstreamTask must gain batch dispatch capability, mirroring TrainingTask."""
        assert issubclass(DownstreamTask, HTCondorWorkflow)
        assert issubclass(DownstreamTask, SlurmWorkflow)


# ---------------------------------------------------------------------------
# add_workflow_settings_from_cfg — resources dict vs. law.cfg fallback
# ---------------------------------------------------------------------------


class _FakeRemoteConfig:
    """Minimal stand-in for `RemoteConfig` (only `custom_content` is touched)."""

    def __init__(self) -> None:
        self.custom_content: list = []


class _FakeTask:
    def __init__(self, resources: dict, task_family: str = "TrainingTask") -> None:
        self.batch_resources = resources
        self._task_family = task_family

    def get_task_family(self) -> str:
        return self._task_family


@pytest.mark.law
class TestAddWorkflowSettingsFromCfg:
    def test_uses_resources_dict_when_non_empty(self) -> None:
        task = _FakeTask(resources={"RequestMemory": 4096, "RequestCpus": 2})
        cfg = add_workflow_settings_from_cfg(task, _FakeRemoteConfig(), workflow_type="htcondor")  # type: ignore
        assert set(cfg.custom_content) == {("RequestMemory", 4096), ("RequestCpus", 2)}

    def test_falls_back_to_law_cfg_section_when_resources_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import luigi

        class _FakeLuigiConfig:
            def has_section(self, section: str) -> bool:
                return section == "TrainingTask_htcondor"

            def items(self, section: str) -> list:
                return [("RequestMemory", "2048")]

            def sections(self) -> list:
                return ["TrainingTask_htcondor"]

        monkeypatch.setattr(luigi.configuration, "get_config", lambda: _FakeLuigiConfig())

        task = _FakeTask(resources={})
        cfg = add_workflow_settings_from_cfg(task, _FakeRemoteConfig(), workflow_type="htcondor")  # type: ignore
        assert cfg.custom_content == [("RequestMemory", "2048")]

    def test_raises_when_resources_empty_and_no_law_cfg_section(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import luigi

        class _FakeLuigiConfig:
            def has_section(self, section: str) -> bool:
                return False

            def items(self, section: str) -> list:
                return []

            def sections(self) -> list:
                return []

        monkeypatch.setattr(luigi.configuration, "get_config", lambda: _FakeLuigiConfig())

        task = _FakeTask(resources={})
        with pytest.raises(ValueError, match="No 'resources' were set"):
            add_workflow_settings_from_cfg(task, _FakeRemoteConfig(), workflow_type="htcondor")  # type: ignore
