"""Tests for the MLflow store set-up shared by ``MainTask`` and ``TrainingTask`` (issues #34, #36).

Each study logs to one experiment in a SQLite store under ``<results_path>/metrics/mlflow.db``.
Several workers creating that database at once corrupt each other's schema migrations, so the store
and the experiment are created under a file lock, once by ``MainTask.requires()`` before any training
is scheduled and again by every ``TrainingTask``.
"""

from __future__ import annotations

import os
from multiprocessing import get_context
from pathlib import Path

import mlflow
import pytest

from needle.tasks.base.training import (
    init_mlflow_store,
    mlflow_experiment_name,
    mlflow_save_dir,
    mlflow_tracking_uri,
)


@pytest.fixture(autouse=True)
def _no_tracking_uri_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def test_mlflow_save_dir_is_metrics_subdir(tmp_path: Path) -> None:
    assert mlflow_save_dir(tmp_path) == str(tmp_path / "metrics")


def test_default_tracking_uri_is_sqlite_under_results_path(tmp_path: Path) -> None:
    assert mlflow_tracking_uri(tmp_path) == f"sqlite:///{tmp_path / 'metrics' / 'mlflow.db'}"


def test_relative_results_path_gives_absolute_uri_and_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert mlflow_tracking_uri("runs") == f"sqlite:///{tmp_path / 'runs' / 'metrics' / 'mlflow.db'}"
    assert mlflow_experiment_name("runs") == str(tmp_path / "runs")


def test_tracking_uri_env_takes_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    assert mlflow_tracking_uri(tmp_path) == "http://localhost:5000"


def test_init_creates_sqlite_store_and_one_experiment(tmp_path: Path) -> None:
    experiment_id = init_mlflow_store(tmp_path)

    assert (tmp_path / "metrics" / "mlflow.db").is_file()
    client = mlflow.MlflowClient(tracking_uri=mlflow_tracking_uri(tmp_path))
    experiment = client.get_experiment(experiment_id)
    assert experiment.name == str(tmp_path)
    assert experiment.artifact_location == (tmp_path / "metrics" / "artifacts").as_uri()


def test_init_is_idempotent(tmp_path: Path) -> None:
    assert init_mlflow_store(tmp_path) == init_mlflow_store(tmp_path)

    client = mlflow.MlflowClient(tracking_uri=mlflow_tracking_uri(tmp_path))
    assert [e.name for e in client.search_experiments() if e.name != "Default"] == [str(tmp_path)]


def test_init_honours_sqlite_tracking_uri_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "shared" / "tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db}")

    init_mlflow_store(tmp_path / "study")

    assert db.is_file()
    assert not (tmp_path / "study" / "metrics" / "mlflow.db").exists()


def test_init_does_not_touch_results_path_with_tracking_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    created: list[tuple[str, str | None]] = []

    class FakeClient:
        def __init__(self, tracking_uri: str) -> None:
            assert tracking_uri == "http://localhost:5000"

        def get_experiment_by_name(self, name: str) -> None:
            return None

        def create_experiment(self, name: str, artifact_location: str | None = None) -> str:
            created.append((name, artifact_location))
            return "7"

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", FakeClient)

    assert init_mlflow_store(tmp_path) == "7"
    assert created == [(str(tmp_path), None)], "a server keeps its own artifact location"
    assert not (tmp_path / "metrics").exists()


def _init_in_worker(results_path: str) -> str:
    """Set up the store in a worker process, like each parallel ``TrainingTask`` does."""
    try:
        return init_mlflow_store(results_path)
    except Exception as e:
        return f"error: {e!r}"


def test_concurrent_workers_on_a_new_store_do_not_race(tmp_path: Path) -> None:
    """Many processes creating the same new store and experiment at once all get the same experiment.

    Without the file lock most of them fail inside MLflow's schema migrations, e.g. with
    ``sqlite3.OperationalError: table experiments already exists``.
    """
    paths = [str(tmp_path / str(i)) for i in range(6) for _ in range(8)]

    with get_context("fork").Pool(8) as pool:
        results = pool.map(_init_in_worker, paths)

    assert not [r for r in results if r.startswith("error")]
    for i in range(6):
        ids = {r for p, r in zip(paths, results) if p == str(tmp_path / str(i))}
        assert len(ids) == 1, "every worker of a study must log to the same experiment"
    assert all(os.path.isfile(os.path.join(p, "metrics", "mlflow.db")) for p in set(paths))
