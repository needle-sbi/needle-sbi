"""Tests for the backend-agnostic downstream-task listing shown by ``--print-status`` (issue #34)."""

from __future__ import annotations

import luigi

from needle.tasks.base.downstream import (
    describe_downstream_tasks,
    downstream_task_summary,
)
from needle.utils.config_schema import DownstreamTaskConfig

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

    def test_lists_names_descriptions_requires_and_branches(self) -> None:
        text = describe_downstream_tasks(
            {
                "histogram": _task(),
                "plot": _task(
                    f"{_MODULE}.UndocumentedTask",
                    requires=["histogram", "validation"],
                    expands={"num_jets": [1, 2], "syst": ["a", "b", "c"]},
                ),
            }
        )
        lines = text.splitlines()

        assert lines[0] == "Downstream tasks (run one with `--downstream <name>`):"
        assert lines[1] == "  histogram  Makes the histograms."
        assert lines[2] == "  plot       (no description)"
        assert lines[3] == "             [requires: histogram, validation; 6 branches over: num_jets, syst]"
        assert len(lines) == 4
