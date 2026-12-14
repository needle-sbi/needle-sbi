"""Tests for needle/api/train.py: train_single().

Real (slow) training test, mirroring tests/trainings/test_fold_task.py's
in-process b2luigi execution pattern.
"""

from __future__ import annotations

import os
from pathlib import Path

import omegaconf
import pytest

from needle.api.train import train_single
from tests.conftest import MainConfigFactory


@pytest.mark.slow
def test_train_single_writes_flat_output(
    config_factory: MainConfigFactory,
    tmp_path: Path,
    fair_universe_demo_parquet: Path,
) -> None:
    estimator_name = list(config_factory().estimators.keys())[0]
    config = config_factory()
    dataset_config = config.estimators[estimator_name].dataset_override
    assert dataset_config
    dataset_config.paths = str(fair_universe_demo_parquet)
    config._resolved = True
    config_file = tmp_path / "config.yaml"
    omegaconf.OmegaConf.save(config, config_file, resolve=True)

    outputs = train_single(config_file=config_file, estimator=estimator_name, results_path=tmp_path)

    assert outputs["ckpt"] == tmp_path / "model.ckpt"
    assert outputs["model_config"] == tmp_path / "model_config.yaml"
    assert outputs["input_models"] == tmp_path / "input_models.json"
    assert outputs["ckpt"].exists()
    assert outputs["model_config"].exists()
    assert outputs["input_models"].exists()

    # single=True writes flat under results_path - no est__/syst__/ensem__/fold__ nesting.
    assert not (tmp_path / f"est__{estimator_name}").exists()


@pytest.mark.slow
def test_train_single_logs_model_to_training_run(
    config_factory: MainConfigFactory,
    tmp_path: Path,
    fair_universe_demo_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model + checkpoint land in the same MLflow run as the metrics, with explicit pip requirements."""
    import mlflow

    from needle.tasks.base.training import BaseTrainingTask

    estimator_name = list(config_factory().estimators.keys())[0]
    config = config_factory()
    dataset_config = config.estimators[estimator_name].dataset_override
    assert dataset_config
    dataset_config.paths = str(fair_universe_demo_parquet)
    config._resolved = True
    config_file = tmp_path / "config.yaml"
    omegaconf.OmegaConf.save(config, config_file, resolve=True)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    train_single(config_file=config_file, estimator=estimator_name, results_path=tmp_path)

    assert (tmp_path / "metrics" / "mlflow.db").is_file()
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'metrics' / 'mlflow.db'}")
    experiments = [e for e in client.search_experiments() if e.name != "Default"]
    assert [e.name for e in experiments] == [str(tmp_path)], "one experiment per study, named by its results path"
    runs = client.search_runs([experiments[0].experiment_id])
    assert len(runs) == 1, "model logging must reuse the training run, not open a new one"
    assert runs[0].data.tags["est"] == estimator_name
    assert runs[0].data.tags["mode"] == "single"
    assert runs[0].info.run_name == f"est={estimator_name}&mode=single"
    assert experiments[0].artifact_location == (tmp_path / "metrics" / "artifacts").as_uri()
    # Lightning's own checkpoints stay in the study, not in the worker's working directory.
    assert list(workdir.iterdir()) == []
    assert (tmp_path / "metrics" / experiments[0].experiment_id / runs[0].info.run_id / "checkpoints").is_dir()

    run_id = runs[0].info.run_id
    assert runs[0].data.metrics, "training metrics missing from the run"
    assert [a.path for a in client.list_artifacts(run_id, "checkpoints")] == ["checkpoints/model.ckpt"]

    # Query the study's store explicitly: training restores MLflow's global tracking URI when it ends.
    logged_models = client.search_logged_models(experiment_ids=[experiments[0].experiment_id])
    assert len(logged_models) == 1
    assert logged_models[0].source_run_id == run_id
    requirements = Path(
        mlflow.artifacts.download_artifacts(
            f"{logged_models[0].artifact_location}/requirements.txt",
            dst_path=str(tmp_path),
            tracking_uri=f"sqlite:///{tmp_path / 'metrics' / 'mlflow.db'}",
        )
    ).read_text()
    for requirement in BaseTrainingTask.mlflow_pip_requirements():
        assert requirement in requirements


@pytest.mark.slow
def test_sequential_studies_log_to_their_own_stores(
    config_factory: MainConfigFactory,
    tmp_path: Path,
    fair_universe_demo_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second ``train_single`` with another results path must not log into the first study's store.

    ``mlflow.set_tracking_uri`` writes ``MLFLOW_TRACKING_URI`` into the environment, which would
    otherwise be read as a user override by the next training in the same process.
    """
    import mlflow

    estimator_name = list(config_factory().estimators.keys())[0]
    config = config_factory()
    dataset_config = config.estimators[estimator_name].dataset_override
    assert dataset_config
    dataset_config.paths = str(fair_universe_demo_parquet)
    config._resolved = True
    config_file = tmp_path / "config.yaml"
    omegaconf.OmegaConf.save(config, config_file, resolve=True)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    uri_before = mlflow.get_tracking_uri()

    studies = [tmp_path / "study_a", tmp_path / "study_b"]
    for study in studies:
        train_single(config_file=config_file, estimator=estimator_name, results_path=study)
        assert "MLFLOW_TRACKING_URI" not in os.environ, "training leaked the tracking URI into the environment"
        assert mlflow.get_tracking_uri() == uri_before, "training leaked MLflow's global tracking URI"

    for study in studies:
        client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{study / 'metrics' / 'mlflow.db'}")
        experiments = [e for e in client.search_experiments() if e.name != "Default"]
        assert [e.name for e in experiments] == [str(study)]
        assert len(client.search_runs([experiments[0].experiment_id])) == 1


@pytest.mark.slow
def test_training_keeps_user_tracking_uri_env(
    config_factory: MainConfigFactory,
    tmp_path: Path,
    fair_universe_demo_parquet: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user-set ``MLFLOW_TRACKING_URI`` is used for logging and still set, unchanged, afterwards."""
    estimator_name = list(config_factory().estimators.keys())[0]
    config = config_factory()
    dataset_config = config.estimators[estimator_name].dataset_override
    assert dataset_config
    dataset_config.paths = str(fair_universe_demo_parquet)
    config._resolved = True
    config_file = tmp_path / "config.yaml"
    omegaconf.OmegaConf.save(config, config_file, resolve=True)
    user_uri = f"sqlite:///{tmp_path / 'shared' / 'tracking.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", user_uri)

    train_single(config_file=config_file, estimator=estimator_name, results_path=tmp_path / "study")

    assert os.environ["MLFLOW_TRACKING_URI"] == user_uri
    assert (tmp_path / "shared" / "tracking.db").is_file()
    assert not (tmp_path / "study" / "metrics" / "mlflow.db").exists()
