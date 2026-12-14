from __future__ import annotations

import os
import sys
from functools import cached_property
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Type

import luigi
from hydra.utils import get_class

from needle.tasks.mixins.hydra import HydraParamsMixin, load_main_config
from needle.utils.config_schema import DownstreamTaskConfig
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("downstream")

_GREEN = "\033[32m"  # law's color for task families
_BLUE = "\033[34m"
_RESET = "\033[0m"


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


def _graph_roots(downstream_tasks: Mapping[str, DownstreamTaskConfig]) -> List[str]:
    """Tasks no other task requires, plus one entry point per group of tasks not reachable from those
    (circular requirements), so that drawing from the roots shows every task.
    """
    required_by_others = {required for task in downstream_tasks.values() for required in task.requires or []}
    roots: List[str] = []
    reached: Set[str] = set()
    candidates = [name for name in downstream_tasks if name not in required_by_others]
    for name in candidates + list(downstream_tasks):
        if name in reached:
            continue
        roots.append(name)
        stack = [name]
        while stack:
            current = stack.pop()
            if current in downstream_tasks and current not in reached:
                reached.add(current)
                stack.extend(downstream_tasks[current].requires or [])
    return roots


def _branch_summary(task_config: DownstreamTaskConfig) -> str:
    """The expansion of a downstream task, e.g. ``x(2 num_jets) x(3 num_lep)``."""
    return " ".join(f"x({len(values)} {name})" for name, values in (task_config.expands or {}).items())


def describe_downstream_tasks(
    downstream_tasks: Optional[Mapping[str, DownstreamTaskConfig]], color: Optional[bool] = None
) -> str:
    """The configured downstream tasks, drawn as a dependency graph below ``DownstreamTask()``.

    As in law's ``--print-status``, the tasks a task requires are drawn below it. Each line has three
    columns: the node of the graph (the ``downstream_tasks`` key), the branches its ``expands`` block
    creates (``x(2 num_jets) x(3 num_lep)``) and its one-line summary (see
    ``downstream_task_summary``). A task required by several others is drawn in full once and referred
    to afterwards.

    Args:
        downstream_tasks: The ``downstream_tasks`` mapping of the config.
        color: Whether to use ANSI colors. By default only if stdout is a terminal and ``NO_COLOR``
            is not set.
    """
    if not downstream_tasks:
        return "No downstream tasks configured (add them under `downstream_tasks` in the config)."

    if color is None:
        color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    def paint(text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if color else text

    # (tree prefix, task name, note shown instead of the branches and summary)
    nodes: List[Tuple[str, str, str]] = []
    drawn: Set[str] = set()

    def add_node(name: str, ancestors: Tuple[str, ...], prefix: str, is_last: bool) -> None:
        head = prefix + ("└── " if is_last else "├── ")
        if name not in downstream_tasks:
            nodes.append((head, name, "(not configured)"))
            return
        if name in ancestors:
            nodes.append((head, name, "(circular requirement)"))
            return
        if name in drawn:
            nodes.append((head, name, "(see above)"))
            return

        drawn.add(name)
        nodes.append((head, name, ""))
        below = prefix + ("    " if is_last else "│   ")
        requires = list(downstream_tasks[name].requires or [])
        for i, required in enumerate(requires):
            add_node(required, ancestors + (name,), below, i == len(requires) - 1)

    roots = _graph_roots(downstream_tasks)
    for i, name in enumerate(roots):
        add_node(name, (), "", i == len(roots) - 1)

    branches = ["" if note else _branch_summary(downstream_tasks[name]) for _, name, note in nodes]
    graph_width = max(len(head) + len(name) for head, name, _ in nodes)
    branch_width = max(map(len, branches))

    lines = [f"{paint('DownstreamTask', _GREEN)}()  run one with `--downstream <name>`, requirements are drawn below"]
    for (head, name, note), branch in zip(nodes, branches):
        columns = [head + paint(name, _BLUE) + " " * (graph_width - len(head) - len(name))]
        if branch_width:  # no empty column if nothing expands
            columns.append(f"{branch:<{branch_width}}")
        columns.append(note or downstream_task_summary(downstream_tasks[name]))
        lines.append("  ".join(columns).rstrip())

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

    @classmethod
    def get_param_values(
        cls, params: Sequence[Tuple[str, luigi.Parameter]], args: Sequence[Any], kwargs: Dict[str, Any]
    ) -> Any:
        """Add the list of configured downstream tasks to the error when ``--downstream`` is missing.

        Without ``--downstream`` there is no task to run, and luigi only says the parameter is
        required. The config is already known (``--config-file``/``--hydra-overrides`` or their
        defaults), so read it and append the same list ``--print-status`` shows.
        """
        try:
            return super().get_param_values(params, args, kwargs)  # type: ignore[misc]
        except luigi.parameter.MissingParameterException as err:
            if not str(err).endswith("requires the 'downstream' parameter to be set"):
                raise
            raise luigi.parameter.MissingParameterException(
                f"{err}\n\n{cls._downstream_listing_for(dict(params), kwargs)}"
            ) from None

    @classmethod
    def _downstream_listing_for(cls, params: Dict[str, luigi.Parameter], kwargs: Dict[str, Any]) -> str:
        """``describe_downstream_tasks`` for the config the given task parameters point to."""
        family = cls.get_task_family()  # type: ignore[attr-defined]
        config_file = kwargs.get("config_file") or params["config_file"].task_value(family, "config_file")
        overrides = kwargs.get("hydra_overrides") or params["hydra_overrides"].task_value(family, "hydra_overrides")
        try:
            config = load_main_config(config_file, overrides)
        except Exception as cfg_err:  # the listing is only a hint, never hide the original error
            return f"(Could not read the config '{config_file}' to list the downstream tasks: {cfg_err})"
        return describe_downstream_tasks(config.downstream_tasks)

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
