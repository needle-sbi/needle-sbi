from __future__ import annotations

import math
from functools import cached_property
from typing import Any, Dict, Mapping, Optional, Type

import luigi
from hydra.utils import get_class

from needle.tasks.mixins.hydra import HydraParamsMixin
from needle.utils.config_schema import DownstreamTaskConfig
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("downstream")


def downstream_task_summary(task_config: DownstreamTaskConfig) -> str:
    """One-line description of a downstream task.

    Uses the config's ``description`` if set, else the first line of the docstring of the
    ``args._target_`` class. Returns an empty string if neither is available (no ``_target_``,
    the class cannot be imported, or it has no docstring of its own).
    """
    if task_config.description:
        return " ".join(str(task_config.description).split())

    target = (task_config.args or {}).get("_target_")
    if not target:
        return ""
    try:
        cls = get_class(str(target))
    except Exception:  # an unimportable target must not break status printing
        return ""
    doc = cls.__dict__.get("__doc__")  # own docstring only, not luigi.Task's
    if not doc or not doc.strip():
        return ""
    return doc.strip().splitlines()[0].strip()


def describe_downstream_tasks(downstream_tasks: Optional[Mapping[str, DownstreamTaskConfig]]) -> str:
    """Human-readable list of the configured downstream tasks, one entry per ``downstream_tasks`` key.

    Each entry shows the task name with its one-line summary (see ``downstream_task_summary``), plus
    the downstream tasks it requires and the number of branches its ``expands`` block creates.
    """
    if not downstream_tasks:
        return "No downstream tasks configured (add them under `downstream_tasks` in the config)."

    width = max(len(name) for name in downstream_tasks)
    lines = ["Downstream tasks (run one with `--downstream <name>`):"]
    for name, task_config in downstream_tasks.items():
        lines.append(f"  {name:<{width}}  {downstream_task_summary(task_config) or '(no description)'}")

        details = []
        if task_config.requires:
            details.append("requires: " + ", ".join(task_config.requires))
        if task_config.expands:
            n_branches = math.prod(len(values) for values in task_config.expands.values())
            details.append(f"{n_branches} branches over: " + ", ".join(task_config.expands))
        if details:
            lines.append(f"  {'':<{width}}  [{'; '.join(details)}]")

    return "\n".join(lines)


class BaseDownstreamMixin(HydraParamsMixin):
    """Backend-agnostic mixin for DownstreamTask.

    Provides shared properties and helpers. Does NOT inherit from ``luigi.Task``
    so backends can compose it freely with their own task base class.
    """

    downstream: str = luigi.Parameter(
        description="Name of the downstream Task to run",
        significant=True,
    )  # type: ignore
    results_path: str = luigi.Parameter(
        description="Directory where results are stored",
        default="runs",
        significant=False,
    )  # type: ignore

    @property
    def downstream_config(self) -> DownstreamTaskConfig:
        downstream_tasks = self.config.downstream_tasks
        if not downstream_tasks or self.downstream not in downstream_tasks:
            raise ValueError(
                f"Unknown downstream task '{self.downstream}'.\n" f"{describe_downstream_tasks(downstream_tasks)}"
            )
        return downstream_tasks[self.downstream]

    @property
    def batch_resources(self) -> Dict[str, Any]:
        """Batch resource requests (e.g. ``request_memory``, ``mem``) for this downstream task.

        Note:
            Named ``batch_resources`` (not ``resources``) to avoid colliding with
            ``luigi.Task.resources``, which the scheduler uses for its own resource-pool
            accounting - see ``BaseTrainingTask.batch_resources`` for why that collision hangs
            the worker.
        """
        return dict(self.downstream_config.resources or {})

    @property
    def downstream_results_path(self) -> str:
        if self.config.results_path_downstream:
            return self.config.results_path_downstream
        if self.results_path:
            return self.results_path
        return self.config.results_path or self.results_path

    def _main_task_class(self) -> Type[luigi.Task]:
        raise NotImplementedError("Backend subclass must implement _main_task_class()")

    @cached_property
    def snapshot_path(self) -> str:
        MainTask = self._main_task_class()
        main = MainTask(
            results_path=self.results_path,
            config_file=self.config_file,
            hydra_overrides=self.hydra_overrides,
        )
        return main.output()["dag_snapshot"].path  # type: ignore
