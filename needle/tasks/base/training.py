from __future__ import annotations

import json
import os
import zlib
from pathlib import Path
from typing import Any, Dict, List, Type
from urllib.parse import urlencode

import hydra
import lightning
import luigi
import mlflow
import torch
from lightning.pytorch.loggers import MLFlowLogger
from omegaconf import OmegaConf

from needle.ml.uncertainty import build_callback
from needle.tasks.mixins.hydra import HydraParamsMixin
from needle.utils.config_schema import EstimatorConfig, SystematicConfig
from needle.utils.config_utils import (
    hydra_check_if_arg_supported,
    hydra_instantiate,
    merge_systematic_config,
)
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("training")


def training_seed(estimator: str, systematic: str, ensemble: int, fold_index: int) -> int:
    """A reproducible random seed that is different for every training of a run.

    Without it every training starts from whatever random state its process happens to have. Local
    workers are forked from one parent and inherit the same state, so all ensemble members of a
    fold were initialised identically and trained into identical networks.
    """
    key = urlencode({"est": estimator, "syst": systematic, "ensem": ensemble, "fold": fold_index})
    return zlib.crc32(key.encode())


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
    def mlflow_logger(self) -> MLFlowLogger | bool:
        if not self.config.mlflow_logging:
            return False

        if self.single:
            experiment_name = urlencode({"est": self.estimator, "mode": "single"})
        else:
            experiment_name = urlencode(
                {
                    "est": self.estimator,
                    "syst": self.systematic,
                    "ens": self.ensemble,
                    "fold": self.fold_index,
                }
            )
        return MLFlowLogger(
            experiment_name=experiment_name,
            save_dir=os.path.join(self.results_path, "metrics"),  # type: ignore
            log_model=False,
        )

    @staticmethod
    def mlflow_pip_requirements() -> List[str]:
        """Pip requirements recorded with the logged MLflow model, pinned to the running versions."""
        return [*mlflow.pytorch.get_default_pip_requirements(), f"lightning=={lightning.__version__}"]  # type: ignore

    def run(self) -> None:
        torch.set_float32_matmul_precision("high")
        # Seed the model initialisation per (estimator, systematic, ensemble, fold): see `training_seed`.
        lightning.seed_everything(
            training_seed(self.estimator, self.systematic, self.ensemble, self.fold_index), workers=True
        )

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

        mlflow_logger = self.mlflow_logger

        trainer: lightning.Trainer = hydra.utils.instantiate(
            trainer_config,
            logger=mlflow_logger,
        )
        # The uncertainty method of the estimator, if one is turned on, observes this training and
        # stores its weight posterior in the checkpoint. It goes first so that a `ModelCheckpoint`
        # saving at the end of an epoch already sees that epoch's update.
        uncertainty_callback = build_callback(self.estimator_config.expands.ensembles.get("uncertainty"))
        if uncertainty_callback is not None:
            trainer.callbacks.insert(0, uncertainty_callback)  # type: ignore[attr-defined]

        trainer.fit(model=model, datamodule=data_module)

        checkpoint_path = Path(self.output()["ckpt"].path)
        trainer.save_checkpoint(checkpoint_path)

        if mlflow_logger:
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
