"""Tests for needle/api/train.py: train_single().

Real (slow) training test, mirroring tests/trainings/test_fold_task.py's
in-process b2luigi execution pattern.
"""

from __future__ import annotations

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

    train_single(config_file=config_file, estimator=estimator_name, results_path=tmp_path)

    client = mlflow.MlflowClient(tracking_uri=f"file:{tmp_path / 'metrics'}")
    experiments = [e for e in client.search_experiments() if e.name != "Default"]
    assert len(experiments) == 1
    runs = client.search_runs([experiments[0].experiment_id])
    assert len(runs) == 1, "model logging must reuse the training run, not open a new one"

    run_id = runs[0].info.run_id
    assert runs[0].data.metrics, "training metrics missing from the run"
    assert [a.path for a in client.list_artifacts(run_id, "checkpoints")] == ["checkpoints/model.ckpt"]

    logged_models = mlflow.search_logged_models(experiment_ids=[experiments[0].experiment_id], output_format="list")
    assert len(logged_models) == 1
    assert logged_models[0].source_run_id == run_id
    requirements = Path(
        mlflow.artifacts.download_artifacts(f"{logged_models[0].artifact_location}/requirements.txt", dst_path=tmp_path)
    ).read_text()
    for requirement in BaseTrainingTask.mlflow_pip_requirements():
        assert requirement in requirements
