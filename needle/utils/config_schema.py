"""This module lists the schema for the needle config by nesting appropriate python dataclasses. These
are then passed to hydra and OmegaConf to build the final container for the config (`MainConfig`) and
ensure accurate typehints throughout the framework.

Adding new fields is as simple as registering the
field in one of the dataclasses then adding the entry to the config. Fields that do not exist in the
config schema will raise an Error by hydra. Some fields are empty in the schema but are then filled
at runtime by other functions. This enables leaving that field empty in the config but also allowing
for manual overrides.

The sibling module to this one `config_utils` stores all the functions that
help construct the config from file.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional

from omegaconf import MISSING

from needle.utils.dataclass import SerializableDataclass


@dataclass
class DatasetConfig(SerializableDataclass):
    """Optional container that is shared between Lightning Datamodule and Module to exchange information
    about the data used. For example, if your data requires a dimension to be a certain integer, this
    can be managed uniquely using this container.
    """

    paths: str = ""
    features_columns: Optional[List[str]] = field(default_factory=list)
    labels_columns: Optional[List[str]] = field(default_factory=list)
    format: str = "automatic"
    dak_reader_kwargs: dict[str, Any] = field(default_factory=dict)
    max_number_events: int = -1


@dataclass
class AggregationSpec(SerializableDataclass):
    """How a set of sibling predictions combine into their parent's prediction.

    `method` is either one of the built-ins "mean", "sum", "best", or a dotted import path to a
    user-supplied aggregation callable matching `needle.api.aggregation.Aggregator`, resolved by
    `needle.api.aggregation.aggregate_siblings` (called as `aggregate_siblings(outputs, method=spec.method,
    metric_key=spec.metric_key)`). There is deliberately no generic `weights` field: a custom
    callable that needs weights (or anything else) captures it itself rather than routing it
    through the framework.
    """

    method: str = "mean"
    metric_key: Optional[
        str
    ] = None  # a `ModelCheckpoint` monitor, e.g. "val_loss": required for "best", passed as `metrics` to any other method


@dataclass
class SystematicConfig(SerializableDataclass):
    """In contrast to the `EstimatorConfig` dataclass, entries here can be inferred from the Asimov
    dataclass, e.g. by adopting the entries from the parent estimator.
    """

    datamodule: Optional[str] = None
    datamodule_override: Optional[Any] = None
    dataset: Optional[str] = None
    dataset_override: Optional[DatasetConfig] = None
    model: Optional[str] = None
    model_override: Optional[Any] = None
    trainer: Optional[str] = None
    trainer_override: Optional[Any] = None
    resources: Optional[dict] = None


@dataclass
class UncertaintyConfig(SerializableDataclass):
    """Turns on an uncertainty method for every network of an estimator.

    With a `method` set, each training runs that method's callback, which stores a distribution over
    the weights of the network in its checkpoint, and `needle.load` evaluates `samples` draws from
    it per network. See `needle.ml.uncertainty` for the methods.
    """

    method: Optional[str] = None  # a name in `needle.ml.uncertainty.METHODS`, e.g. "swag"; None turns it off
    samples: int = 20  # weight samples `needle.load` draws per trained network (0: use the trained weights only)
    scale: float = 0.5  # multiplies the covariance the samples are drawn with
    options: dict[str, Any] = field(default_factory=dict)  # passed to the method's training callback


@dataclass
class EnsembleConfig(SerializableDataclass):
    """Also accepts a plain int in the config, e.g. `ensembles: 3`, resolved to `num` by
    `config_utils.resolve_defaults`.
    """

    num: int = 1
    aggregation: AggregationSpec = field(default_factory=AggregationSpec)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)


@dataclass
class FoldConfig(SerializableDataclass):
    """Also accepts a plain int in the config, e.g. `folds: 5`, resolved to `num` by
    `config_utils.resolve_defaults`.
    """

    num: int = 1
    aggregation: AggregationSpec = field(default_factory=AggregationSpec)


@dataclass
class ExpansionConfig(SerializableDataclass):
    ensembles: Any = 1  # type: int | EnsembleConfig
    systematics: dict[str, SystematicConfig] = field(default_factory=lambda: {"nominal": SystematicConfig()})
    folds: Any = 1  # type: int | FoldConfig


@dataclass
class EstimatorConfig(SerializableDataclass):
    """Config for modules used during training.

    Important:
        The field to be used afterwards in the code is `*_override`, as this is the resolved field,
        the name is just a str and needs to be populated manually afterwards.

    Each field can be defined in two ways:

    1. By name (str): `dataset="fair_universe"`. This string is resolved at runtime using
        `needle.registry.resolve_defaults` to produce the actual DictConfig in the corresponding
        `*_override` field.

    2. By override (DictConfig / dataclass): Usual `dataset_override=DatasetConfig(...)`.
        If provided, the resolver will use this directly and not overwrite it.
    """

    datamodule: str = MISSING
    datamodule_override: Optional[Any] = None
    dataset: Optional[str] = None
    dataset_override: Optional[DatasetConfig] = field(default_factory=DatasetConfig)
    model: str = MISSING
    model_override: Optional[Any] = None
    trainer: str = MISSING
    trainer_override: Optional[Any] = None
    expands: ExpansionConfig = field(default_factory=ExpansionConfig)
    requires: Optional[List[str]] = None
    resources: Optional[dict] = None
    systematic_aggregation: AggregationSpec = field(default_factory=lambda: AggregationSpec(method="mean"))


@dataclass
class DownstreamTaskConfig(SerializableDataclass):
    requires: Optional[List[str]] = None
    args: Optional[dict[str, Any]] = field(default_factory=dict)
    expands: Optional[dict[str, Any]] = field(default_factory=dict)
    resources: Optional[dict] = None


@dataclass
class MainConfig(SerializableDataclass):
    estimators: dict[str, EstimatorConfig] = field(default_factory=dict)
    downstream_tasks: Optional[dict[str, DownstreamTaskConfig]] = field(default_factory=dict)
    results_path: Optional[str] = None
    results_path_downstream: Optional[str] = None
    custom_settings: Any = None
    mlflow_logging: bool = True
    _resolved: bool = False
