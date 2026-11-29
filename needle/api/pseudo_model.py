"""A whole finished run as one `nn.Module`.

`PseudoModel` compiles the `DAG` read by `needle.api.graph.read_dag` into an execution plan:

1. Every leaf checkpoint is loaded and fingerprinted (class structure, parameter and buffer shapes).
2. Leaves with the same fingerprint form a `_Group`, whatever estimator, systematic, ensemble or fold
   they belong to. A group keeps one template module and the members' weights stacked along a new
   leading axis, and evaluates all members in a single `torch.vmap` call.
3. Each estimator's leaf outputs are laid out as one ``[systematic, ensemble, fold, ...]`` tensor and
   aggregated by reducing those axes. Estimators that are not rectangular, or that use a custom
   aggregation callable, are aggregated by walking the tree with `aggregate_siblings` instead.

If the run was trained with an uncertainty method (`needle.ml.uncertainty`), step 1 replaces every
leaf by several networks whose weights are drawn from the leaf's weight posterior. They are ordinary
members of the groups, and add a ``sample`` axis behind ``fold``. `PseudoModel.uncertainty` turns
the spread along these axes into an uncertainty of the output.

Use `needle.load` to build one.
"""

from __future__ import annotations

import copy
import math
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
)

import torch
import torch.nn as nn
from torch.func import functional_call, vmap

from needle.api.aggregation import aggregate_siblings
from needle.api.eval import Estimator, _Node, _resolve_devices, load_leaf
from needle.api.graph import DAG, EstimatorNode, read_dag
from needle.api.ratio import density_ratio
from needle.ml.uncertainty import WeightPosterior
from needle.utils.config_schema import AggregationSpec
from needle.utils.config_utils import merge_systematic_config
from needle.utils.logging import ColorFormatter

logger = ColorFormatter.get_logger("pseudo_model")

Execution = Literal["auto", "vectorized", "sequential"]
_EXECUTIONS = get_args(Execution)
_BUILTIN_METHODS = ("mean", "sum", "best")
_SIMPLE_TYPES = (bool, int, float, str, type(None))

_N_PROBE = 4  # members used to time the loop and to measure vmap memory during calibration
_MEMORY_FRACTION = 0.5  # share of the free device memory one vmap chunk may use
_VMAP_MARGIN = 0.9  # vmap must beat the loop by this factor to be chosen: on a tie the loop needs less memory

Output = Union[torch.Tensor, Dict[str, torch.Tensor]]


class Uncertainty(NamedTuple):
    """The output of a run with its uncertainty, see `PseudoModel.uncertainty`.

    All four tensors have the shape of one network's output, ``[batch, ...]``.
    """

    mean: torch.Tensor  # average over every network and weight sample
    std: torch.Tensor  # total uncertainty: sqrt(within**2 + between**2)
    within: torch.Tensor  # spread of the weight samples around their network, averaged over the networks
    between: torch.Tensor  # spread between the trained networks


def _sampled_models(
    model: nn.Module, posterior: WeightPosterior, n_samples: int, scale: float, seed: int
) -> List[nn.Module]:
    """`n_samples` copies of `model` whose weights are draws from `posterior`, reproducible for a `seed`."""
    parameters = dict(model.named_parameters())
    unknown = [name for name in posterior.names() if name not in parameters]
    if unknown:
        raise ValueError(f"The weight posterior names parameters the model does not have: {unknown[:3]}")

    generator = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(n_samples):
        copy_ = copy.deepcopy(model)
        own = dict(copy_.named_parameters())
        with torch.no_grad():
            for name, value in posterior.sample(generator=generator, scale=scale).items():
                own[name].copy_(value)
        samples.append(copy_)

    return samples


def _fingerprint(model: nn.Module) -> Tuple[Any, ...]:
    """What two models must share to be evaluated as one batched model: the same module tree and
    plain attributes (activation choices, dropout rates, ...) and the same parameter/buffer layout.
    """
    modules = tuple(
        (
            name,
            type(module).__module__,
            type(module).__qualname__,
            tuple(sorted((k, repr(v)) for k, v in vars(module).items() if isinstance(v, _SIMPLE_TYPES))),
        )
        for name, module in model.named_modules()
    )
    parameters = tuple((name, tuple(p.shape), str(p.dtype)) for name, p in model.named_parameters())
    buffers = tuple((name, tuple(b.shape), str(b.dtype)) for name, b in model.named_buffers())
    return modules, parameters, buffers


class _Group(nn.Module):
    """Structurally identical models evaluated together.

    The first member is kept as the template module. Every parameter, and every buffer whose value
    differs between members (e.g. BatchNorm running statistics), is stacked along a new leading axis
    and registered as a non-persistent buffer, so `.to()` moves it with the module. Buffers that are
    equal across members stay on the template and are shared.

    The members can be evaluated in two ways:

    - "vmap": one `torch.vmap` call over the stacked weights (optionally in chunks of members). Wins
      when the per-member work is small, so that call overhead dominates.
    - "loop": one ordinary module call per member. The member modules are views into the stacked
      weights, so they cost no extra memory. Wins when a single member already keeps the device
      busy, where "vmap" only adds memory.

    With ``execution="auto"`` the group measures both on the first call of each batch-size bucket
    (powers of two) and keeps the faster one for that bucket; see `_calibrate`.
    """

    def __init__(self, keys: List[str], models: List[nn.Module], execution: Execution, chunk_size: Optional[int]):
        super().__init__()
        self.keys = keys
        self.execution = execution
        self.chunk_size = chunk_size
        self.template = models[0]
        self.strategy = "vmap" if execution == "vectorized" else "loop"  # the strategy of the latest call
        self._vmap_supported = True
        self._choices: Dict[int, Tuple[str, Optional[int]]] = {}  # batch-size bucket -> (strategy, chunk size)
        self._member_modules: Optional[List[nn.Module]] = None

        tensors = [dict(model.named_parameters()) for model in models]
        template_buffers = dict(models[0].named_buffers())
        for name, value in template_buffers.items():
            if any(not torch.equal(dict(model.named_buffers())[name], value) for model in models[1:]):
                for model_tensors, model in zip(tensors, models):
                    model_tensors[name] = dict(model.named_buffers())[name]

        self._names = list(tensors[0])
        for i, name in enumerate(self._names):
            stacked = torch.stack([t[name].detach() for t in tensors], dim=0)
            self.register_buffer(f"_stacked_{i}", stacked, persistent=False)

    def __len__(self) -> int:
        return len(self.keys)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        # `.to()` / `.double()` replace the stacked tensors, so the member views must be rebuilt.
        self._member_modules = None
        return super()._apply(fn, *args, **kwargs)

    def _stacked(self) -> Dict[str, torch.Tensor]:
        return {name: getattr(self, f"_stacked_{i}") for i, name in enumerate(self._names)}

    def _members(self) -> List[nn.Module]:
        """One module per member whose weights are views into the stacked tensors."""
        if self._member_modules is None:
            members = []
            for index in range(len(self)):
                member = copy.deepcopy(self.template)
                for name, stacked in self._stacked().items():
                    path, _, attribute = name.rpartition(".")
                    owner = member.get_submodule(path) if path else member
                    if attribute in owner._parameters:
                        owner._parameters[attribute] = nn.Parameter(stacked[index], requires_grad=False)
                    else:
                        owner._buffers[attribute] = stacked[index]
                members.append(member)
            self._member_modules = members

        return self._member_modules

    def _loop(self, args: Tuple[Any, ...], kwargs: Dict[str, Any], count: Optional[int] = None) -> torch.Tensor:
        return torch.stack([member(*args, **kwargs) for member in self._members()[:count]], dim=0)

    def _vmap(
        self,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
        chunk_size: Optional[int],
        count: Optional[int] = None,
    ) -> torch.Tensor:
        stacked = self._stacked()
        if count is not None:
            stacked = {name: tensor[:count] for name, tensor in stacked.items()}

        def member(tensors: Dict[str, torch.Tensor], *member_args: Any) -> torch.Tensor:
            return functional_call(self.template, tensors, member_args, kwargs)

        return vmap(member, in_dims=(0,) + (None,) * len(args), chunk_size=chunk_size)(stacked, *args)

    def _vmap_within_memory(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> torch.Tensor:
        """The vectorised call, with the chunk size halved for as long as the device runs out of memory.

        The reduced chunk size is kept for later calls. With one member per chunk and still no
        room, the out-of-memory error is raised.
        """
        while True:
            try:
                return self._vmap(args, kwargs, self.chunk_size)
            except torch.OutOfMemoryError:
                current = self.chunk_size or len(self)
                if current <= 1:
                    raise
                self.chunk_size = current // 2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.warning(
                    f"Vectorising {current} x {type(self.template).__name__} at once does not fit in memory; "
                    f"continuing with chunks of {self.chunk_size}."
                )

    @staticmethod
    def _batch_size(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> int:
        for value in (*args, *kwargs.values()):
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                return value.shape[0]
        return 0

    def _calibrate(self, bucket: int, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> torch.Tensor:
        """Choose "vmap" or "loop" for this batch-size bucket by timing both on the real input.

        The loop is timed on a few members and scaled, since its cost per member is constant. "vmap"
        is first probed on a few members to measure its memory per member, which sets a chunk size
        that fits the free device memory, and is then timed on the whole group. The result of the
        chosen strategy is returned, so the calibrating call is an ordinary (slower) call.
        """
        device = self._stacked_0.device  # type: ignore[union-attr]
        on_cuda = device.type == "cuda"

        def timed(function: Any) -> Tuple[float, torch.Tensor]:
            function()  # warm-up
            if on_cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = function()
            if on_cuda:
                torch.cuda.synchronize(device)
            return time.perf_counter() - start, output

        n_probe = min(len(self), _N_PROBE)
        loop_time, _ = timed(lambda: self._loop(args, kwargs, n_probe))
        loop_time *= len(self) / n_probe

        try:
            chunk_size = self.chunk_size
            if on_cuda:
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                self._vmap(args, kwargs, None, n_probe)
                torch.cuda.synchronize(device)
                per_member = max(torch.cuda.max_memory_allocated(device) - before, 1) / n_probe
                free = torch.cuda.mem_get_info(device)[0]
                available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                chunk_size = min(chunk_size or len(self), max(1, int(_MEMORY_FRACTION * available / per_member)))

            if chunk_size is not None and chunk_size >= len(self):
                chunk_size = None

            vmap_time, output = timed(lambda: self._vmap(args, kwargs, chunk_size))
        except torch.OutOfMemoryError:
            if on_cuda:
                torch.cuda.empty_cache()
            vmap_time, output = math.inf, None
        except Exception as exc:  # vmap support depends on the model's operations
            logger.warning(
                f"Group of {len(self)} x {type(self.template).__name__} cannot be vectorised ({exc}); "
                f"evaluating its members one at a time instead."
            )
            self._vmap_supported = False
            self.strategy = "loop"
            return self._loop(args, kwargs)

        if output is not None and vmap_time < _VMAP_MARGIN * loop_time:
            self._choices[bucket] = ("vmap", chunk_size)
            self.strategy = "vmap"
            return output

        self._choices[bucket] = ("loop", None)
        self.strategy = "loop"
        return self._loop(args, kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Outputs of every member, stacked: ``[n_members, ...]``."""
        if self.execution == "vectorized":
            return self._vmap_within_memory(args, kwargs)

        batch_size = self._batch_size(args, kwargs)
        if self.execution == "sequential" or len(self) == 1 or not self._vmap_supported or batch_size == 0:
            self.strategy = "loop"
            return self._loop(args, kwargs)

        bucket = batch_size.bit_length()
        choice = self._choices.get(bucket)
        if choice is None:
            return self._calibrate(bucket, args, kwargs)

        self.strategy, chunk_size = choice
        return self._vmap(args, kwargs, chunk_size) if self.strategy == "vmap" else self._loop(args, kwargs)

    def describe(self) -> str:
        """How this group is evaluated, for `PseudoModel.plan`."""
        if self.execution != "auto" or len(self) == 1 or not self._vmap_supported:
            return self.strategy
        if not self._choices:
            return "auto (not calibrated yet)"

        parts = []
        for bucket, (strategy, chunk_size) in sorted(self._choices.items()):
            low, high = 1 << (bucket - 1), (1 << bucket) - 1
            chunk = f", chunks of {chunk_size}" if chunk_size else ""
            parts.append(f"batch {low}-{high}: {strategy}{chunk}")
        return "auto (" + "; ".join(parts) + ")"


class _ShardedGroup(nn.Module):
    """A group whose members are split into contiguous shards, one per device.

    Every shard is an ordinary `_Group` living on its own device and choosing its own strategy. A call
    copies the inputs to each device, evaluates the shards concurrently (one thread per extra device;
    the first shard runs in the calling thread) and gathers the outputs on the first shard's device
    in the original member order.

    This helps when a single device is already saturated by the work, i.e. large batches of large
    networks. For small workloads the copies and threads cost more than they save.
    """

    def __init__(
        self, keys: List[str], models: List[nn.Module], execution: Execution, chunk_size: Optional[int], n_shards: int
    ) -> None:
        super().__init__()
        self.keys = keys
        bounds = [round(i * len(keys) / n_shards) for i in range(n_shards + 1)]
        self.shards = nn.ModuleList(
            _Group(keys[low:high], models[low:high], execution, chunk_size) for low, high in zip(bounds, bounds[1:])
        )
        self._pool: Optional[ThreadPoolExecutor] = None

    def __len__(self) -> int:
        return len(self.keys)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_pool"] = None  # threads are neither copyable nor picklable; recreated on demand
        return state

    @property
    def template(self) -> nn.Module:
        return self.shards[0].template  # type: ignore[union-attr,return-value]

    def place(self, devices: Sequence[torch.device]) -> None:
        """Move shard ``i`` to ``devices[i]``."""
        for shard, device in zip(self.shards, devices):
            shard.to(device)

    @staticmethod
    def _run(shard: _Group, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> torch.Tensor:
        device = shard._stacked_0.device  # type: ignore[union-attr]

        def move(value: Any) -> Any:
            return value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value

        with torch.no_grad():  # grad mode is thread-local, so it is set again in every worker
            return shard(*(move(arg) for arg in args), **{name: move(value) for name, value in kwargs.items()})

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=len(self.shards) - 1, thread_name_prefix="needle-shard")

        first, *others = self.shards
        futures = [self._pool.submit(self._run, shard, args, kwargs) for shard in others]  # type: ignore[arg-type]
        output = self._run(first, args, kwargs)  # type: ignore[arg-type]
        return torch.cat([output, *(future.result().to(output.device, non_blocking=True) for future in futures)], dim=0)

    def describe(self) -> str:
        parts = []
        for shard in self.shards:
            assert isinstance(shard, _Group)
            parts.append(f"{shard._stacked_0.device}: {len(shard)} via {shard.describe()}")  # type: ignore[union-attr]
        return " | ".join(parts)


def _check_metric(scores: Dict[str, torch.Tensor], spec: AggregationSpec, n_siblings: int) -> Optional[torch.Tensor]:
    """The score tensor `spec` compares, validated like `Estimator._sibling_metrics`."""
    if n_siblings == 1 or (spec.metric_key is None and spec.method != "best"):
        return None

    metric = scores.get(spec.metric_key) if spec.metric_key else None
    if metric is None or bool(torch.isnan(metric).any()):
        raise ValueError(
            f"Aggregation {spec.method!r} needs `metric_key` to name a metric monitored by a "
            f"ModelCheckpoint in every checkpoint, got {spec.metric_key!r}."
        )

    return metric


def _reduce_axis(
    outputs: torch.Tensor,
    dim: int,
    spec: AggregationSpec,
    scores: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Aggregate the siblings along `dim` (the innermost remaining hierarchy axis) with a built-in
    method. Returns the parents, the spread between the siblings and the parents' scores.
    """
    n_siblings = outputs.shape[dim]
    metric = _check_metric(scores, spec, n_siblings)
    parent_scores = {name: score.amin(dim=dim) for name, score in scores.items()}

    if n_siblings == 1:
        aggregated = outputs.squeeze(dim)
        return aggregated, torch.zeros_like(aggregated), parent_scores

    if spec.method == "mean":
        return outputs.mean(dim=dim), outputs.std(dim=dim), parent_scores

    if spec.method == "sum":
        return outputs.sum(dim=dim), outputs.std(dim=dim) * math.sqrt(n_siblings), parent_scores

    assert metric is not None  # "best": guaranteed by `_check_metric`
    best = metric.argmin(dim=dim).to(outputs.device)
    index = best.reshape(*best.shape, *([1] * (outputs.dim() - dim)))
    index = index.expand(*best.shape, 1, *outputs.shape[dim + 1 :])
    aggregated = torch.take_along_dim(outputs, index, dim=dim).squeeze(dim)
    return aggregated, torch.zeros_like(aggregated), parent_scores


def _aggregate_nodes(nodes: List[_Node], spec: AggregationSpec) -> Tuple[_Node, torch.Tensor]:
    output, std = aggregate_siblings(
        [node.output for node in nodes],
        method=spec.method,
        metrics=Estimator._sibling_metrics(nodes, spec),
        metric_key=spec.metric_key,
    )
    scores = {
        name: min(node.scores[name] for node in nodes)
        for name in nodes[0].scores
        if all(name in node.scores for node in nodes)
    }
    return _Node(output, scores), std


class PseudoModel(nn.Module):
    """Every trained model of a run behind a single ``model(x)`` call.

    Args:
        results_path: Results directory of a finished `MainTask` run.
        estimators: The estimator(s) to return. Defaults to the run's final estimators, i.e. those no
            other estimator requires.
        device: Where the weights live and inputs are moved to. Defaults to the current accelerator,
            or the CPU.
        devices: Spread every group over several devices: a number of accelerators (starting from
            `device`) or an explicit list, whose first entry is where inputs go and outputs come back
            to. Pays off for large batches of large networks, where one device is saturated. A later
            ``.to(device)`` gathers everything on that one device again.
        execution: How the members of a group are evaluated. "vectorized" uses one `torch.vmap` call
            per group (split into chunks if the device runs out of memory) and raises if a model
            does not support it. "sequential" evaluates one member at
            a time. "auto" (default) measures both on the first call of each batch-size bucket and
            keeps the faster one, chunking the vectorised call to fit the free device memory; a group
            whose model `torch.vmap` cannot handle is evaluated sequentially.
        root: Aggregation method ("mean", "sum" or a dotted path, as in `AggregationSpec.method`)
            combining several returned estimators into one tensor. Without it, several estimators are
            returned as a ``{name: tensor}`` dict.
        chunk_size: Vectorise at most this many members of a group at once, to bound memory. "auto"
            lowers it further if the free device memory requires.
        samples: Weight samples drawn per trained network, for a run trained with an uncertainty
            method (``expands.ensembles.uncertainty`` in the config). Defaults to the number in the
            config. 0 evaluates the trained weights only, as for a run without a method.
        scale: Multiplies the covariance the weight samples are drawn with. Defaults to the config.
        seed: Seed of the weight samples. The same seed gives the same model.

    Examples:
        >>> import needle
        >>> model = needle.load("runs/my_run")
        >>> y = model(x)
        >>> y, std = model(x, return_std=True)
        >>> per_model = model.members(x)        # [systematic, ensemble, fold, batch, ...]
        >>> mean, std, within, between = model.uncertainty(x)
        >>> print(model.plan)

    Inputs are passed unchanged to every leaf model, so a model whose ``forward`` takes several
    arguments is called as ``model(x, other)``. ``return_std`` and ``systematics`` are reserved
    keyword names.
    """

    def __init__(
        self,
        results_path: Any,
        estimators: Optional[Union[str, Sequence[str]]] = None,
        device: Optional[Union[str, torch.device]] = None,
        execution: Execution = "auto",
        root: Optional[str] = None,
        chunk_size: Optional[int] = None,
        snapshot_file: str = "dag_snapshot.json",
        devices: Optional[Union[int, Sequence[Union[str, torch.device]]]] = None,
        samples: Optional[int] = None,
        scale: Optional[float] = None,
        seed: int = 0,
    ) -> None:
        super().__init__()

        if samples is not None and samples < 0:
            raise ValueError(f"`samples` must not be negative, got {samples}")

        if execution not in _EXECUTIONS:
            raise ValueError(f"Unknown execution mode: {execution!r}. Expected one of {_EXECUTIONS}.")

        self.dag: DAG = read_dag(results_path, snapshot_file)
        self.execution: Execution = execution
        self.root = root
        self._outputs = self._select(estimators)

        if devices is None or isinstance(devices, int):
            placement = _resolve_devices(str(device) if device is not None else None, devices or 1)
        else:
            placement = [torch.device(d) for d in devices]
            if not placement:
                raise ValueError("`devices` must name at least one device")

        self.groups = nn.ModuleList()
        # estimator -> one (group index, position in group) per leaf, in `EstimatorNode.leaves` order
        self._slots: Dict[str, List[Tuple[int, int]]] = {}
        self._scores: Dict[str, List[Dict[str, float]]] = {}
        # estimator -> weight samples per leaf; 0 if its leaves are evaluated with their trained weights
        self._n_samples: Dict[str, int] = {}
        self._compile(chunk_size, len(placement), samples, scale, seed)

        self.to(placement[0])
        for group in self.groups:
            if isinstance(group, _ShardedGroup):
                group.place(placement)

        super().train(False)

    def _select(self, estimators: Optional[Union[str, Sequence[str]]]) -> List[str]:
        if estimators is None:
            return self.dag.sinks

        names = [estimators] if isinstance(estimators, str) else list(estimators)
        unknown = [name for name in names if name not in self.dag.estimators]
        if unknown or not names:
            raise KeyError(f"Unknown estimator(s) {unknown!r}. Available are: {list(self.dag.estimators)}")

        return names

    def _compile(
        self, chunk_size: Optional[int], n_devices: int, samples: Optional[int], scale: Optional[float], seed: int
    ) -> None:
        cpu = torch.device("cpu")
        members: Dict[Tuple[Any, ...], List[Tuple[str, nn.Module]]] = {}
        location: Dict[str, List[Tuple[Tuple[Any, ...], int]]] = {}

        for name in self._outputs:
            node = self.dag.estimators[name]
            configs = {s: merge_systematic_config(node.config, s) for s in node.systematics}
            input_models = self.dag.input_models(name)
            self._scores[name] = []

            uncertainty = node.config.expands.ensembles.uncertainty
            n_samples = samples if samples is not None else (uncertainty.samples if uncertainty.method else 0)
            sample_scale = scale if scale is not None else uncertainty.scale
            self._n_samples[name] = n_samples

            for leaf in node.leaves:
                config = configs[leaf.systematic]
                loaded = load_leaf(config.model_override, config.dataset_override, leaf.checkpoint, cpu, input_models)
                self._scores[name].append(loaded.scores)

                if n_samples == 0:
                    models = [loaded.model]
                elif loaded.posterior is None:
                    raise ValueError(
                        f"`samples={n_samples}` needs a weight posterior, but {leaf.checkpoint} has none. Train the "
                        f"estimator {name!r} with `expands.ensembles.uncertainty.method` set, or pass `samples=0`."
                    )
                else:
                    leaf_seed = zlib.crc32(f"{seed}&{leaf.key}".encode())
                    models = _sampled_models(loaded.model, loaded.posterior, n_samples, sample_scale, leaf_seed)

                location[leaf.key] = []
                for i, model in enumerate(models):
                    fingerprint = _fingerprint(model)
                    group = members.setdefault(fingerprint, [])
                    location[leaf.key].append((fingerprint, len(group)))
                    group.append((f"{leaf.key}&sample={i}" if n_samples else leaf.key, model))

            if n_samples and any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in loaded.model.modules()):
                logger.warning(
                    f"Estimator {name!r} uses batch normalisation: its running statistics belong to the trained "
                    "weights and are not recomputed for the sampled weights."
                )

        group_index = {fingerprint: i for i, fingerprint in enumerate(members)}
        for group in members.values():
            keys, models = [key for key, _ in group], [model for _, model in group]
            n_shards = min(n_devices, len(models))
            if n_shards > 1:
                self.groups.append(_ShardedGroup(keys, models, self.execution, chunk_size, n_shards))
            else:
                self.groups.append(_Group(keys, models, self.execution, chunk_size))

        # Leaf-major order: all samples of the first leaf, then all of the second, ...
        for name in self._outputs:
            self._slots[name] = [
                (group_index[fingerprint], position)
                for leaf in self.dag.estimators[name].leaves
                for fingerprint, position in location[leaf.key]
            ]

        n_models = sum(len(slots) for slots in self._slots.values())
        logger.info(f"Compiled {n_models} models into {len(self.groups)} group(s)")

    def train(self, mode: bool = True) -> PseudoModel:
        """Inference only: the leaf models always stay in eval mode."""
        super().train(False)
        self.training = mode
        return self

    @property
    def device(self) -> torch.device:
        tensor = next(self.buffers(), None)
        return tensor.device if tensor is not None else torch.device("cpu")

    @property
    def estimators(self) -> List[str]:
        """The estimators this model returns."""
        return list(self._outputs)

    @property
    def plan(self) -> str:
        """A readable description of the execution plan."""
        lines = [f"PseudoModel({self.dag.results_path}) on {self.device}, execution={self.execution!r}"]

        for i, group in enumerate(self.groups):
            assert isinstance(group, (_Group, _ShardedGroup))
            n_params = sum(p.numel() for p in group.template.parameters())
            lines.append(
                f"  group {i}: {len(group)} x {type(group.template).__name__} "
                f"({n_params:,} parameters each) via {group.describe()}"
            )

        for name in self._outputs:
            node = self.dag.estimators[name]
            used = sorted({g for g, _ in self._slots[name]})
            layout = "x".join(map(str, node.shape)) if node.shape else "ragged"
            n_samples = self._n_samples[name]
            sampled = f" x {n_samples} weight samples ({node.config.expands.ensembles.uncertainty.method})"
            lines.append(
                f"  estimator {name!r}: {len(node.leaves)} models [systematics x ensembles x folds = {layout}]"
                f"{sampled if n_samples else ''} "
                f"in group(s) {used}; folds: {node.fold_aggregation.method}, "
                f"ensembles: {node.ensemble_aggregation.method}, systematics: {node.systematic_aggregation.method}"
                f"{' (tree walk)' if not self._reducible(node) else ''}"
            )

        if len(self._outputs) > 1:
            lines.append(f"  root: {self.root or 'none (returns a dict per estimator)'}")

        return "\n".join(lines)

    def __getitem__(self, estimator: str) -> PseudoModel:
        """A view returning only `estimator`. It shares the weights of this model."""
        if estimator not in self._outputs:
            raise KeyError(f"Estimator {estimator!r} is not loaded. Loaded are: {self._outputs}")

        view = copy.copy(self)
        view._outputs = [estimator]
        return view

    @staticmethod
    def _reducible(node: EstimatorNode) -> bool:
        specs = (node.fold_aggregation, node.ensemble_aggregation, node.systematic_aggregation)
        return node.shape is not None and all(spec.method in _BUILTIN_METHODS for spec in specs)

    def _to_device(self, value: Any) -> Any:
        return value.to(self.device) if isinstance(value, torch.Tensor) else value

    def _leaf_outputs(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Evaluate every needed group once; per estimator, the outputs of its leaves ``[n_leaves, ...]``,
        or ``[n_leaves * n_samples, ...]`` (all samples of a leaf together) if its weights are sampled.
        """
        args = tuple(self._to_device(arg) for arg in args)
        kwargs = {name: self._to_device(value) for name, value in kwargs.items()}
        needed = sorted({g for name in self._outputs for g, _ in self._slots[name]})
        group_outputs = {g: self.groups[g](*args, **kwargs) for g in needed}

        outputs: Dict[str, torch.Tensor] = {}
        for name in self._outputs:
            slots = self._slots[name]
            groups = {g for g, _ in slots}

            if len(groups) == 1:
                stacked = group_outputs[slots[0][0]]
                positions = [p for _, p in slots]
                if positions != list(range(stacked.shape[0])):
                    stacked = stacked[torch.tensor(positions, device=stacked.device)]
            else:
                stacked = torch.stack([group_outputs[g][p] for g, p in slots], dim=0)

            outputs[name] = stacked

        return outputs

    def _selection(self, node: EstimatorNode, systematics: Optional[Sequence[str]]) -> List[str]:
        if systematics is None:
            return node.systematics

        requested = [systematics] if isinstance(systematics, str) else list(systematics)
        unknown = [s for s in requested if s not in node.systematics]
        if unknown or not requested:
            raise ValueError(
                f"Unknown systematics {unknown!r} for estimator {node.name!r}. Available are: {node.systematics}"
            )

        return [s for s in node.systematics if s in requested]

    def _aggregate(
        self, node: EstimatorNode, outputs: torch.Tensor, systematics: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fold -> ensemble -> systematic aggregation of one estimator's leaf outputs.

        The weight samples of a leaf, if any, are averaged first: they stand for that one leaf.
        """
        outputs = self._per_leaf(node, outputs)
        if self._n_samples[node.name]:
            outputs = outputs.mean(dim=1)

        keep = [i for i, leaf in enumerate(node.leaves) if leaf.systematic in systematics]
        if len(keep) != len(node.leaves):
            outputs = outputs[torch.tensor(keep, device=outputs.device)]

        leaf_scores = [self._scores[node.name][i] for i in keep]

        if self._reducible(node):
            assert node.shape is not None
            hierarchy = (len(systematics), node.shape[1], node.shape[2])
            outputs = outputs.reshape(*hierarchy, *outputs.shape[1:])
            names = {name for scores in leaf_scores for name in scores}
            scores = {
                name: torch.tensor([s.get(name, math.nan) for s in leaf_scores], dtype=torch.float64).reshape(hierarchy)
                for name in names
            }
            outputs, _, scores = _reduce_axis(outputs, 2, node.fold_aggregation, scores)
            outputs, _, scores = _reduce_axis(outputs, 1, node.ensemble_aggregation, scores)
            aggregated, std, _ = _reduce_axis(outputs, 0, node.systematic_aggregation, scores)
            return aggregated, std

        leaves = [node.leaves[i] for i in keep]
        systematic_nodes: List[_Node] = []
        for systematic in systematics:
            ensemble_nodes: List[_Node] = []

            for ensemble in sorted({leaf.ensemble for leaf in leaves if leaf.systematic == systematic}):
                fold_nodes = [
                    _Node(outputs[i], leaf_scores[i])
                    for i, leaf in enumerate(leaves)
                    if leaf.systematic == systematic and leaf.ensemble == ensemble
                ]
                ensemble_nodes.append(_aggregate_nodes(fold_nodes, node.fold_aggregation)[0])

            systematic_nodes.append(_aggregate_nodes(ensemble_nodes, node.ensemble_aggregation)[0])

        result, std = _aggregate_nodes(systematic_nodes, node.systematic_aggregation)
        return result.output, std

    def _per_leaf(self, node: EstimatorNode, outputs: torch.Tensor) -> torch.Tensor:
        """``[n_leaves, n_samples, ...]`` if the weights of `node` are sampled, else `outputs` unchanged."""
        n_samples = self._n_samples[node.name]
        return outputs.reshape(len(node.leaves), n_samples, *outputs.shape[1:]) if n_samples else outputs

    @torch.no_grad()
    def members(self, *args: Any, systematics: Optional[Sequence[str]] = None, **kwargs: Any) -> Output:
        """The un-aggregated outputs of every leaf model.

        Returns ``[systematic, ensemble, fold, ...]`` for a rectangular estimator and ``[leaf, ...]``
        (in `EstimatorNode.leaves` order) otherwise; a ``{name: tensor}`` dict for several estimators.
        If the weights are sampled, a ``sample`` axis follows ``fold`` (or ``leaf``).
        """
        result: Dict[str, torch.Tensor] = {}

        for name, outputs in self._leaf_outputs(args, kwargs).items():
            node = self.dag.estimators[name]
            outputs = self._per_leaf(node, outputs)
            selected = self._selection(node, systematics)
            keep = [i for i, leaf in enumerate(node.leaves) if leaf.systematic in selected]
            if len(keep) != len(node.leaves):
                outputs = outputs[torch.tensor(keep, device=outputs.device)]
            if node.shape is not None:
                outputs = outputs.reshape(len(selected), node.shape[1], node.shape[2], *outputs.shape[1:])
            result[name] = outputs

        return result[self._outputs[0]] if len(self._outputs) == 1 else result

    @torch.no_grad()
    def uncertainty(
        self,
        *args: Any,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        systematics: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Union[Uncertainty, Dict[str, Uncertainty]]:
        """The output of the run and its uncertainty, from the spread of the networks.

        Every trained network :math:`n` (each ensemble member and fold of the selected systematics)
        contributes its outputs :math:`y_{nm}` for :math:`M` weight samples :math:`m`. With
        :math:`\\mu_n` and :math:`\\sigma_n^2` the mean and variance over the samples of network
        :math:`n`, the uncertainty is the variance of the mixture of the networks' posteriors:

        .. math::

            \\sigma^2 = \\underbrace{\\frac{1}{N}\\sum_n \\sigma_n^2}_{\\text{within}^2}
                     + \\underbrace{\\operatorname{Var}_n[\\mu_n]}_{\\text{between}^2} .

        ``between`` is corrected for the noise the finite number of samples adds to each
        :math:`\\mu_n` (by :math:`\\text{within}^2 / M`). For a run without weight samples ``within``
        is zero and ``std`` is the spread between the networks.

        This is the spread of a single network around the average, i.e. how far a network trained
        the same way may lie from the output. It does not shrink as networks are added, and it
        cannot see an error that all networks have in common.

        Args:
            *args: Passed to every leaf model.
            transform: Applied to the output of every network before any statistics, e.g.
                `needle.log_density_ratio` to get the uncertainty of :math:`\\log r(x)`. The returned
                ``mean`` is then the mean of the transformed outputs.
            systematics: Restrict to these systematics (default: all trained).
            **kwargs: Passed to every leaf model.

        Returns:
            An `Uncertainty` ``(mean, std, within, between)``; a ``{name: Uncertainty}`` dict for
            several estimators.
        """
        result: Dict[str, Uncertainty] = {}

        for name, outputs in self._leaf_outputs(args, kwargs).items():
            node = self.dag.estimators[name]
            n_samples = self._n_samples[name]
            selected = self._selection(node, systematics)
            keep = [i for i, leaf in enumerate(node.leaves) if leaf.systematic in selected]

            outputs = outputs if transform is None else transform(outputs)
            outputs = self._per_leaf(node, outputs) if n_samples else outputs.unsqueeze(1)
            if len(keep) != len(node.leaves):
                outputs = outputs[torch.tensor(keep, device=outputs.device)]

            n_networks, n_draws = outputs.shape[:2]
            network_means = outputs.mean(dim=1)
            mean = network_means.mean(dim=0)
            within2 = outputs.var(dim=1).mean(dim=0) if n_draws > 1 else torch.zeros_like(mean)
            between2 = network_means.var(dim=0) if n_networks > 1 else torch.zeros_like(mean)
            if n_networks > 1:
                between2 = (between2 - within2 / n_draws).clamp_min(0.0)
            result[name] = Uncertainty(mean, (within2 + between2).sqrt(), within2.sqrt(), between2.sqrt())

        return result[self._outputs[0]] if len(self._outputs) == 1 else result

    def density_ratio(self, *args: Any, prior_ratio: float = 1.0, eps: float = 1e-7, **kwargs: Any) -> Output:
        """The likelihood ratio ``r(x) = p(x | y=1) / p(x | y=0)`` of a run whose networks are classifiers.

        Evaluates the pseudo-model, whose aggregated output is then the classifier score ``s(x)``,
        and applies the ratio trick ``r = s / (1 - s)`` (see `needle.api.ratio.density_ratio`).
        Weighting events drawn from ``p(x | y=0)`` by ``r(x)`` makes them follow ``p(x | y=1)``.

        Only meaningful when the leaf models return probabilities in (0, 1), as
        `needle.ml.lightning.models.RatioClassifierModule` does. Arguments other than `prior_ratio`
        and `eps` are passed to `forward`.
        """
        score = self(*args, **kwargs)

        if isinstance(score, dict):
            return {name: density_ratio(value, prior_ratio, eps) for name, value in score.items()}

        return density_ratio(score, prior_ratio, eps)

    @torch.no_grad()
    def forward(
        self,
        *args: Any,
        return_std: bool = False,
        systematics: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Union[Output, Tuple[Output, Output]]:
        """Evaluate every model and aggregate.

        Args:
            *args: Passed to every leaf model.
            **kwargs: Passed to every leaf model.
            return_std: Also return the spread between the siblings of the outermost aggregation.
                Spreads of the inner levels are not propagated.
            systematics: Restrict the aggregation to these systematics (default: all trained).

        Returns:
            One tensor for a single estimator, or when `root` combines several. Otherwise a
            ``{estimator: tensor}`` dict. With ``return_std=True``, an ``(output, std)`` pair.
        """
        means: Dict[str, torch.Tensor] = {}
        stds: Dict[str, torch.Tensor] = {}

        for name, outputs in self._leaf_outputs(args, kwargs).items():
            node = self.dag.estimators[name]
            means[name], stds[name] = self._aggregate(node, outputs, self._selection(node, systematics))

        if len(self._outputs) == 1:
            mean, std = means[self._outputs[0]], stds[self._outputs[0]]
        elif self.root is not None:
            mean, std = aggregate_siblings([means[name] for name in self._outputs], method=self.root)
        else:
            return (means, stds) if return_std else means

        return (mean, std) if return_std else mean


def load(
    results_path: Any,
    estimator: Optional[Union[str, Sequence[str]]] = None,
    device: Optional[Union[str, torch.device]] = None,
    execution: Execution = "auto",
    root: Optional[str] = None,
    chunk_size: Optional[int] = None,
    devices: Optional[Union[int, Sequence[Union[str, torch.device]]]] = None,
    samples: Optional[int] = None,
    scale: Optional[float] = None,
    seed: int = 0,
) -> PseudoModel:
    """Load a finished run as a single model. See `PseudoModel` for the arguments.

    Examples:
        >>> import needle
        >>> model = needle.load("runs/my_run")
        >>> y = model(x)
        >>> model = needle.load("runs/my_run", devices=2)   # spread over two accelerators
        >>> model = needle.load("runs/my_run", samples=30)  # 30 weight samples per trained network
    """
    return PseudoModel(
        results_path,
        estimators=estimator,
        device=device,
        execution=execution,
        root=root,
        chunk_size=chunk_size,
        devices=devices,
        samples=samples,
        scale=scale,
        seed=seed,
    )


__all__ = [
    "PseudoModel",
    "Uncertainty",
    "load",
]
