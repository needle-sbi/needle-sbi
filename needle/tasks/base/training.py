from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Type
from urllib.parse import urlencode

import hydra
import lightning
import luigi
import mlflow
import torch
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import OmegaConf

from needle.tasks.mixins.hydra import HydraParamsMixin
from needle.utils.config_schema import EstimatorConfig, SystematicConfig
from needle.utils.config_utils import (
    hydra_check_if_arg_supported,
    hydra_instantiate,
    merge_systematic_config,
)
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("training")


def mlflow_save_dir(results_path: str | os.PathLike[str]) -> str:
    """Directory holding the local MLflow store (``mlflow.db``) and its artifacts for a given results path."""
    return os.path.join(os.path.abspath(results_path), "metrics")


def mlflow_tracking_uri(results_path: str | os.PathLike[str]) -> str:
    """Tracking URI ``TrainingTask`` logs to: ``MLFLOW_TRACKING_URI`` if set, else SQLite under ``results_path``."""
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{os.path.join(mlflow_save_dir(results_path), 'mlflow.db')}"


def mlflow_experiment_name(results_path: str | os.PathLike[str]) -> str:
    """Name of the single MLflow experiment of a study: its absolute results path.

    One experiment holds every training run of the study; runs are told apart by their
    ``est``/``syst``/``ens``/``fold`` (or ``est``/``mode=single``) tags. The absolute path keeps
    studies apart when several share one tracking server via ``MLFLOW_TRACKING_URI``.
    """
    return os.path.abspath(results_path)


def init_mlflow_store(results_path: str | os.PathLike[str]) -> str:
    """Create the study's MLflow store and experiment if needed, and return the experiment id.

    A new SQLite store is created by running MLflow's database migrations. Several workers doing
    that on the same new ``mlflow.db`` at once corrupt each other's migrations (``table ... already
    exists``, ``Online migration expected to match one row``), and racing ``create_experiment`` calls
    fail with ``RESOURCE_ALREADY_EXISTS``. For a local store, both steps therefore run under a file
    lock next to the database. ``MainTask`` calls this once before scheduling any training (issue #34),
    and every ``TrainingTask`` calls it again, so a ``TrainingTask`` run on its own is safe too.

    With a remote ``MLFLOW_TRACKING_URI`` only the experiment is created, with the server's default
    artifact location.
    """
    from filelock import FileLock
    from mlflow.exceptions import MlflowException
    from mlflow.utils.file_utils import local_file_uri_to_path
    from mlflow.utils.uri import is_local_uri

    tracking_uri = mlflow_tracking_uri(results_path)
    experiment_name = mlflow_experiment_name(results_path)

    store_path: str | None = None  # file system path of a local store, None for a remote one
    if tracking_uri.startswith("sqlite:///"):
        store_path = tracking_uri[len("sqlite:///") :]
    elif is_local_uri(tracking_uri, is_tracking_or_registry_uri=True):
        store_path = local_file_uri_to_path(tracking_uri)

    def get_or_create() -> str:
        client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is not None:
            return experiment.experiment_id
        # A SQLite store's default artifact root is ./mlartifacts in the worker's cwd: keep artifacts in the study.
        artifact_location = Path(mlflow_save_dir(results_path), "artifacts").as_uri() if store_path else None
        try:
            return client.create_experiment(experiment_name, artifact_location=artifact_location)
        except MlflowException:  # created concurrently through a remote server
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
            return experiment.experiment_id

    if store_path is None:
        return get_or_create()

    os.makedirs(os.path.dirname(os.path.abspath(store_path)), exist_ok=True)
    with FileLock(os.path.abspath(store_path).rstrip(os.sep) + ".lock"):
        return get_or_create()


@contextmanager
def preserve_mlflow_tracking_uri() -> Iterator[None]:
    """Restore MLflow's tracking URI and the ``MLFLOW_TRACKING_URI`` environment variable on exit.

    ``mlflow.set_tracking_uri`` (called by Lightning's ``MLFlowLogger`` and by ``TrainingTask``
    itself) also writes ``MLFLOW_TRACKING_URI`` to ``os.environ``. Without restoring it, a second
    training in the same process with another ``results_path`` would read the first study's
    database URI as a user override (see ``mlflow_tracking_uri``) and log into that study.
    """
    from mlflow.tracking._tracking_service import utils as tracking_utils

    env_before = os.environ.get("MLFLOW_TRACKING_URI")
    uri_before = tracking_utils._tracking_uri
    try:
        yield
    finally:
        # Resets MLflow's global URI (and its tracer provider); with None it also unsets the env variable.
        mlflow.set_tracking_uri(uri_before)  # type: ignore[arg-type]
        if env_before is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = env_before


class StudyMLFlowLogger(MLFlowLogger):
    """``MLFlowLogger`` whose ``save_dir`` is the study's ``metrics/`` directory for any tracking URI.

    Lightning's ``ModelCheckpoint`` writes to ``<logger.save_dir>/<experiment_id>/<run_id>/checkpoints``
    and falls back to the worker's working directory when ``save_dir`` is ``None``, which
    ``MLFlowLogger`` returns for every URI except ``file:``. Pinning it keeps those checkpoints in the study.
    """

    def __init__(self, *args: Any, metrics_dir: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._metrics_dir = metrics_dir

    @property
    def save_dir(self) -> str:
        return self._metrics_dir


class BaseTrainingTask(HydraParamsMixin, luigi.Task):
    """Backend-agnostic base for the leaf training task.

    Runs the PyTorch Lightning training loop for a single fold.
    Backends override ``output()``, ``output_as_dict()``, and ``_estimator_task_class()``
    to bind to a specific execution backend.
    """

    results_path: str = luigi.Parameter(
        description="Root directory where results are saved.",
        significant=False,
    )  # type: ignore
    estimator: str = luigi.Parameter(
        description="Name of the estimator (must be included in config).",
        significant=True,
    )  # type: ignore
    systematic: str = luigi.Parameter(
        description="Name of the systematic uncertainty.",
        default="nominal",
        significant=True,
    )  # type: ignore
    ensemble: int = luigi.IntParameter(
        description="Index of the ensemble (type: int).",
        default=0,
        significant=True,
    )  # type: ignore
    fold_index: int = luigi.IntParameter(
        description="Index of the cross-validation fold (type: int)",
        default=0,
        significant=True,
    )  # type: ignore
    single: bool = luigi.BoolParameter(
        description="Train this estimator directly, ignoring `requires` and `expands` entirely "
        "(no upstream estimators, no systematic/ensemble/fold fan-out). Writes flat output "
        "directly under results_path with no est__/syst__/ensem__/fold__ nesting, so it can "
        "never collide with a real DAG run's outputs in the same results_path.",
        default=False,
        significant=False,
    )  # type: ignore

    @property
    def abs_results_path(self) -> Path:
        if self.single:
            return Path(os.path.abspath(self.results_path))

        return Path(
            os.path.join(
                os.path.abspath(self.results_path),
                f"est__{self.estimator}",
                f"syst__{self.systematic}",
                f"ensem__{self.ensemble}",
                f"fold__{self.fold_index}",
            )
        )

    @property
    def estimator_config(self) -> EstimatorConfig:
        return self.config.estimators[self.estimator]

    @property
    def systematic_config(self) -> SystematicConfig:
        """Override Estimator config with Systematic fields

        Returns:
            SystematicConfig: Container with overridden fields for the current Systematics config
        """
        return merge_systematic_config(self.estimator_config, self.systematic)

    @property
    def batch_resources(self) -> Dict[str, Any]:
        """Batch resource requests (e.g. ``request_memory``, ``mem``) for this training run.

        Shallow-merges the estimator's ``resources`` dict with the active systematic's
        ``resources`` dict, with systematic keys being prioritized.

        Note:
            Deliberately named ``batch_resources`` rather than ``resources``: ``luigi.Task``
            reserves ``resources`` for its own scheduler-side resource-pool accounting (see
            ``luigi.scheduler.Scheduler._has_resources``), which caps any resource name not
            explicitly configured in a global ``[resources]`` section at 1 unit. Reusing that
            name here would make the scheduler treat e.g. ``request_memory: 8192`` as a request
            for 8192 units of a pool capped at 1, so the task would never be scheduled and any
            worker (``needle run`` or ``law run``) would hang forever at "Running Worker ...".
        """
        resources = dict(self.estimator_config.resources or {})
        systematic_resources = self.estimator_config.expands.systematics[self.systematic].resources
        if systematic_resources:
            resources.update(systematic_resources)
        return resources

    @property
    def input_model_paths(self) -> Dict[str, str]:
        """Collect checkpoint paths from all upstream estimators."""
        model_paths_dict: Dict[str, str] = {}
        training_task: BaseTrainingTask

        for estimator_task in self.requires():
            for systematic_task in estimator_task.requires():
                for ensemble_task in systematic_task.requires():
                    for fold_task in ensemble_task.requires():
                        (training_task,) = fold_task.requires()
                        key = urlencode(
                            {
                                "est": estimator_task.estimator,
                                "syst": systematic_task.systematic,
                                "ensem": ensemble_task.ensemble,
                                "fold": fold_task.fold_index,
                            }
                        )
                        path: str = training_task.output_as_dict(training_task.output())["ckpt"].path  # type: ignore
                        model_paths_dict[key] = path

        return model_paths_dict

    @staticmethod
    def output_as_dict(task_output: Dict[str, Any]) -> Dict[str, Any]:
        """Return output dict as-is. Law backend overrides to unwrap remote TargetCollection."""
        return task_output

    def output(self) -> Dict[str, Any]:  # type: ignore
        """Base implementation of the return files as plain luigi Targets

        Returns:
            Dict[str, Any]: Output dict with .ckpt, model_config
        """
        base = str(self.abs_results_path)
        return {
            "ckpt": luigi.LocalTarget(os.path.join(base, "model.ckpt")),
            "model_config": luigi.LocalTarget(os.path.join(base, "model_config.yaml")),
            "input_models": luigi.LocalTarget(os.path.join(base, "input_models.json")),
        }

    def _estimator_task_class(self) -> Type[luigi.Task]:
        raise NotImplementedError("Backend subclass must implement _estimator_task_class()")

    def requires(self) -> List[Any]:
        if self.single or not self.estimator_config.requires:
            return []

        EstimatorTask = self._estimator_task_class()
        return [
            EstimatorTask(
                config_file=str(self.config_file),
                hydra_overrides=self.hydra_overrides,
                estimator=dependency,
                results_path=self.results_path,
            )
            for dependency in self.estimator_config.requires
        ]

    @property
    def mlflow_logger(self) -> MLFlowLogger | Literal[False]:
        if not self.config.mlflow_logging:
            return False

        if self.single:
            tags: Dict[str, Any] = {"est": self.estimator, "mode": "single"}
        else:
            tags = {"est": self.estimator, "syst": self.systematic, "ens": self.ensemble, "fold": self.fold_index}
        init_mlflow_store(self.results_path)
        return StudyMLFlowLogger(
            experiment_name=mlflow_experiment_name(self.results_path),
            run_name=urlencode(tags),
            tracking_uri=mlflow_tracking_uri(self.results_path),
            tags={key: str(value) for key, value in tags.items()},
            log_model=False,
            metrics_dir=mlflow_save_dir(self.results_path),
        )

    @staticmethod
    def mlflow_pip_requirements() -> List[str]:
        """Pip requirements recorded with the logged MLflow model, pinned to the running versions."""
        return [*mlflow.pytorch.get_default_pip_requirements(), f"lightning=={lightning.__version__}"]  # type: ignore

    def run(self) -> None:
        # The tracking URI MLflow and Lightning set while training must not leak into a later training of
        # another study in the same process (e.g. sequential ``train_single`` calls).
        with preserve_mlflow_tracking_uri():
            self._train()

    def _train(self) -> None:
        torch.set_float32_matmul_precision("high")

        if self.single:
            model_config = self.estimator_config.model_override
            datamodule_config = self.estimator_config.datamodule_override
            dataset_config = self.estimator_config.dataset_override
            trainer_config = self.estimator_config.trainer_override
        else:
            model_config = self.systematic_config.model_override
            datamodule_config = self.systematic_config.datamodule_override
            dataset_config = self.systematic_config.dataset_override
            trainer_config = self.systematic_config.trainer_override

        model: lightning.LightningModule = hydra_instantiate(
            model_config,
            dataset_config=dataset_config,
            input_models=self.input_model_paths,
        )

        folds_api_arguments = ["fold_index", "n_folds"]
        data_module_supports_folds: bool = all(
            hydra_check_if_arg_supported(datamodule_config, p) for p in folds_api_arguments
        )

        if not data_module_supports_folds:
            logger.warning(
                "The datamodule does not support the API for cross-fold validation. "
                f"Your datamodule must accept the arguments: {folds_api_arguments} (type=int)"
            )

        data_module: lightning.LightningDataModule = hydra_instantiate(
            datamodule_config,  # type: ignore
            dataset_config=dataset_config,
            input_models=self.input_model_paths,
            fold_index=0 if self.single else self.fold_index,
            n_folds=1 if self.single else self.estimator_config.expands.folds.num,
        )

        # Resolved before Lightning's logger sets MLFLOW_TRACKING_URI as a side effect.
        tracking_uri = mlflow_tracking_uri(self.results_path)
        mlflow_logger = self.mlflow_logger

        trainer: lightning.Trainer = hydra.utils.instantiate(
            trainer_config,
            logger=mlflow_logger,
        )
        trainer.fit(model=model, datamodule=data_module)

        checkpoint_path = Path(self.output()["ckpt"].path)
        trainer.save_checkpoint(checkpoint_path)

        if mlflow_logger:
            mlflow.set_tracking_uri(tracking_uri)
            with mlflow.start_run(run_id=mlflow_logger.run_id):
                # pt2 needs a concrete input_example; user models have arbitrary forward() signatures.
                # Explicit pip_requirements skip MLflow's requirement inference, which reloads the model in a
                # subprocess to record its imports and can take minutes (up to its 120 s timeout).
                mlflow.pytorch.log_model(  # type: ignore
                    pytorch_model=model,
                    name="model",
                    serialization_format="pickle",
                    pip_requirements=self.mlflow_pip_requirements(),
                )
                mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")

        with open(Path(self.output()["model_config"].path), "w") as f:
            OmegaConf.save(model_config, f)

        with open(self.output()["input_models"].path, "w") as f:
            json.dump(self.input_model_paths, f)

        if self.single:
            logger.info(f"Successfully completed training for Estimator '{self.estimator}'")
