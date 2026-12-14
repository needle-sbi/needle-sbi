"""Tests for the backend-agnostic downstream-task listing shown by ``--print-status`` (issue #34)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import luigi
import omegaconf
import pytest

from needle.tasks.base.downstream import (
    BaseDownstreamMixin,
    describe_downstream_tasks,
    downstream_task_summary,
)
from needle.utils.config_schema import DownstreamTaskConfig

if TYPE_CHECKING:
    from tests.conftest import MainConfigFactory

_MODULE = __name__


class DocumentedTask(luigi.Task):
    """Makes the histograms.

    Longer explanation that must not show up in the one-line summary.
    """


class UndocumentedTask(luigi.Task):
    pass


def _task(target: str = f"{_MODULE}.DocumentedTask", **kwargs: object) -> DownstreamTaskConfig:
    return DownstreamTaskConfig(args={"_target_": target}, **kwargs)  # type: ignore[arg-type]


class TestDownstreamTaskSummary:
    def test_config_description_wins_over_docstring(self) -> None:
        assert downstream_task_summary(_task(description="From the config")) == "From the config"

    def test_multiline_description_is_collapsed_to_one_line(self) -> None:
        assert downstream_task_summary(_task(description="  two\n  lines ")) == "two lines"

    def test_falls_back_to_first_docstring_line(self) -> None:
        assert downstream_task_summary(_task()) == "Makes the histograms."

    def test_inherited_luigi_docstring_is_not_used(self) -> None:
        assert downstream_task_summary(_task(f"{_MODULE}.UndocumentedTask")) == ""

    def test_unimportable_target_gives_empty_summary(self) -> None:
        assert downstream_task_summary(_task("no.such.module.Task")) == ""

    def test_missing_target_gives_empty_summary(self) -> None:
        assert downstream_task_summary(DownstreamTaskConfig(args={})) == ""


class TestDescribeDownstreamTasks:
    def test_no_tasks(self) -> None:
        assert "No downstream tasks configured" in describe_downstream_tasks({})
        assert "No downstream tasks configured" in describe_downstream_tasks(None)

    def test_draws_graph_branches_and_description_columns(self) -> None:
        text = describe_downstream_tasks(
            {
                "histogram": _task(),
                "plot": _task(
                    description="Plots",
                    requires=["histogram", "validation"],
                    expands={"num_jets": [1, 2], "syst": ["a", "b", "c"]},
                ),
            },
            color=False,
        )

        assert text.splitlines()[1:] == [
            "└── plot            x(2 num_jets) x(3 syst)  Plots",
            "    ├── histogram                            Makes the histograms.",
            "    └── validation                           (not configured)",
        ]

    def test_empty_description_and_branch_column_leave_no_text(self) -> None:
        text = describe_downstream_tasks({"plot": _task(f"{_MODULE}.UndocumentedTask")}, color=False)

        assert text.splitlines()[1:] == ["└── plot"]

    def test_shared_requirement_is_drawn_once(self) -> None:
        text = describe_downstream_tasks(
            {"a": _task(), "b": _task(requires=["a"]), "c": _task(requires=["a"])}, color=False
        )

        assert text.count("Makes the histograms.") == 3
        assert "(see above)" in text

    def test_circular_requirements_are_still_listed(self) -> None:
        text = describe_downstream_tasks({"a": _task(requires=["b"]), "b": _task(requires=["a"])}, color=False)

        assert "└── a" in text
        assert "(circular requirement)" in text

    def test_colors_only_when_requested(self) -> None:
        tasks = {"histogram": _task()}

        colored = describe_downstream_tasks(tasks, color=True)

        assert "\033[32mDownstreamTask\033[0m()" in colored
        assert "\033[34mhistogram\033[0m" in colored
        assert "\033" not in describe_downstream_tasks(tasks, color=False)


class _PlainDownstreamTask(BaseDownstreamMixin, luigi.Task):
    """Minimal backend-free task, so the default test run covers the missing-``--downstream`` hint."""


class _DownstreamTaskWithExtraParam(BaseDownstreamMixin, luigi.Task):
    extra: str = luigi.Parameter()  # type: ignore[assignment]


class TestMissingDownstreamParameter:
    """Without ``--downstream``, the missing-parameter error lists the configured downstream tasks."""

    @staticmethod
    def _config_file(config_factory: MainConfigFactory, tmp_path: Path) -> str:
        config = config_factory()
        config.downstream_tasks = {
            "histogram": _task(description="Makes histograms"),
            "plot": _task(description="Makes the plots", requires=["histogram"]),
        }
        config._resolved = True
        config_file = tmp_path / "config.yaml"
        omegaconf.OmegaConf.save(config, config_file, resolve=True)
        return str(config_file)

    def test_error_lists_the_downstream_tasks(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = self._config_file(config_factory, tmp_path)

        with pytest.raises(luigi.parameter.MissingParameterException) as excinfo:
            _PlainDownstreamTask(config_file=config_file)

        message = str(excinfo.value)
        assert "requires the 'downstream' parameter to be set" in message
        assert "run one with `--downstream <name>`" in message
        assert "Makes histograms" in message
        assert "Makes the plots" in message

    def test_unreadable_config_keeps_the_original_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope" / "config.yaml"

        with pytest.raises(luigi.parameter.MissingParameterException) as excinfo:
            _PlainDownstreamTask(config_file=str(missing))

        message = str(excinfo.value)
        assert "requires the 'downstream' parameter to be set" in message
        assert f"Could not read the config '{missing}'" in message

    def test_other_missing_parameters_are_left_alone(self, config_factory: MainConfigFactory, tmp_path: Path) -> None:
        config_file = self._config_file(config_factory, tmp_path)

        with pytest.raises(luigi.parameter.MissingParameterException) as excinfo:
            _DownstreamTaskWithExtraParam(config_file=config_file, downstream="histogram")

        assert "requires the 'extra' parameter to be set" in str(excinfo.value)
        assert "run one with" not in str(excinfo.value)
