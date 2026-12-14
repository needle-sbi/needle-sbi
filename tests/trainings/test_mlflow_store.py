"""Tests for the MLflow file-store pre-initialisation done by ``MainTask`` (issue #34).

Several ``TrainingTask`` workers opening the same, not yet existing MLflow file store at the same
time race on creating its default experiment (``metrics/0/meta.yaml``); all but one crash. The
store is therefore created once by ``MainTask.requires()`` before any training is scheduled.
"""

from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import mlflow
import pytest

from needle.tasks.base.training import init_mlflow_file_store, mlflow_save_dir


def test_mlflow_save_dir_is_metrics_subdir(tmp_path: Path) -> None:
    assert mlflow_save_dir(tmp_path) == str(tmp_path / "metrics")


def test_init_creates_default_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    init_mlflow_file_store(tmp_path)

    assert (tmp_path / "metrics" / "0" / "meta.yaml").is_file()


def test_init_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    init_mlflow_file_store(tmp_path)
    init_mlflow_file_store(tmp_path)

    assert (tmp_path / "metrics" / "0" / "meta.yaml").is_file()


def test_init_is_noop_with_tracking_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    init_mlflow_file_store(tmp_path)

    assert not (tmp_path / "metrics").exists()


def _open_store(uri: str) -> bool:
    """Open an MLflow client on ``uri`` in a worker process, like a ``TrainingTask``'s logger does."""
    try:
        mlflow.tracking.MlflowClient(tracking_uri=uri)
    except Exception:
        return False
    return True


def test_concurrent_workers_after_init_do_not_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many processes opening the pre-created store at once must not trip MLflow's create race.

    Without ``init_mlflow_file_store`` this fails intermittently with
    ``Exception: Yaml file '.../metrics/0/meta.yaml' exists as ...``.
    """
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    uris = []
    for i in range(10):
        init_mlflow_file_store(tmp_path / str(i))
        uris += [f"file:{mlflow_save_dir(tmp_path / str(i))}"] * 8

    with get_context("fork").Pool(8) as pool:
        results = pool.map(_open_store, uris)

    assert all(results)
