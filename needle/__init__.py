"""NEEDLE: A Workflow Orchestrator for Neural Simulation Based Inference Methods."""

import importlib
from typing import TYPE_CHECKING

import needle.utils.logging  # noqa: F401

if TYPE_CHECKING:
    from needle import etl, ml, utils
    from needle.api import (
        DAG,
        Aggregator,
        Estimator,
        InitResult,
        PseudoModel,
        RunResult,
        UnknownTaskError,
        aggregate_siblings,
        configure_b2luigi,
        configure_law,
        density_ratio,
        init,
        load,
        load_config,
        load_snapshot,
        log_density_ratio,
        read_dag,
        run,
        train_single,
    )

__all__ = [
    "etl",
    "ml",
    "utils",
    "load_config",
    "train_single",
    "run",
    "RunResult",
    "UnknownTaskError",
    "init",
    "InitResult",
    "configure_law",
    "configure_b2luigi",
    "Estimator",
    "aggregate_siblings",
    "Aggregator",
    "load_snapshot",
    "PseudoModel",
    "load",
    "DAG",
    "read_dag",
    "density_ratio",
    "log_density_ratio",
]

_SUBMODULES = {"etl", "ml", "utils", "eval"}
_API_NAMES = set(__all__) - _SUBMODULES


def __getattr__(name: str) -> object:
    if name in _SUBMODULES:
        module = importlib.import_module(f"needle.{name}")
        globals()[name] = module
        return module

    if name in _API_NAMES:
        value = getattr(importlib.import_module("needle.api"), name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:  # PEP 562
    return sorted(__all__)
