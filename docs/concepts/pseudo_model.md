# The Pseudo-Model

A NEEDLE run trains one network per combination of *estimator*, *systematic variation*,
*ensemble member* and *cross-validation fold*. A modest configuration already produces hundreds or
thousands of checkpoints. What you want afterwards is none of them individually: it is their
combination, for example the mean over folds, then over ensemble members, then over systematic
variations.

The pseudo-model makes that combination a single object:

```python
import needle

model = needle.load("runs/my_run")   # every checkpoint of the run, as one torch.nn.Module
y = model(x)                         # one aggregated tensor
```

::: {admonition} In short
:class: tip

- {py:func}`needle.load <needle.api.pseudo_model.load>` needs only the results directory of a
  finished run.
- The result is an ordinary, frozen `torch.nn.Module`.
- The networks are evaluated one at a time, all at once with `torch.vmap`, or spread over several
  GPUs. By default the faster of the first two is measured and chosen for you.
:::

A complete worked example, from simulated events to a validated result, is in
[Three-Body Likelihood Ratio](../examples/three_body_ratio/index.md).

## Inverting the DAG

The training graph fans *out* from one task to many trainings (see
[DAG Workflow](task_hierarchy.md)). The pseudo-model walks the same graph in the opposite direction
and fans *in* from many networks to one output. Every coordinating task of the training graph
becomes an aggregation point.

```{figure} ../diagrams/pseudo_model/dag_inversion.svg
:alt: The training graph and its inversion
:width: 90%

The training graph and its inversion, for one estimator with one systematic variation, two ensemble
members and three folds. Blue nodes are networks: a training task on the left, the trained network
on the right. Orange nodes are aggregation points.
```

### What a finished run leaves on disk

The pseudo-model depends on exactly three things written by the orchestrator:

```text
<results_path>/
├── config.yaml             the fully resolved configuration
├── dag_snapshot.json       one entry per trained network
└── est__<estimator>/syst__<systematic>/ensem__<i>/fold__<k>/
    ├── model.ckpt          Lightning checkpoint
    ├── model_config.yaml
    └── input_models.json   checkpoints of upstream estimators
```

`dag_snapshot.json` records *which* networks exist: a flat mapping from the position of a network
in the graph to its checkpoint.

```json
{
  "est=ratio&syst=nominal&ensem=0&fold=0": "/.../ensem__0/fold__0/model.ckpt",
  "est=ratio&syst=nominal&ensem=0&fold=1": "/.../ensem__0/fold__1/model.ckpt"
}
```

`config.yaml` records *how* they combine. Each level carries an aggregation with a `method`
(`mean`, `sum`, `best`, or the dotted path of your own callable) and an optional `metric_key`:

```yaml
estimators:
  ratio:
    systematic_aggregation: {method: mean}
    expands:
      ensembles: {num: 100, aggregation: {method: mean}}
      folds:     {num: 10,  aggregation: {method: mean}}
```

No task object, scheduler or training code is involved, so a run can be loaded on another machine
long after the orchestrator finished. If the directory was moved, checkpoints are located relative
to its new position.

## Using a pseudo-model

```python
import needle

model = needle.load("runs/my_run")

y = model(x)                              # aggregated output
y, std = model(x, return_std=True)        # with the spread of the outermost aggregation
per_network = model.members(x)            # [systematics, ensembles, folds, batch, ...]
mean, std, within, between = model.uncertainty(x)   # from the spread of the networks
print(model.plan)                         # what was loaded and how it is evaluated
```

| Call | Returns |
| --- | --- |
| `model(x)` | The aggregated output of the run. A dictionary keyed by estimator name if the run has several output estimators and no `root` aggregation is given. |
| `model(x, return_std=True)` | The output and the spread of the outermost aggregation level. |
| `model(x, systematics=[...])` | The output using only the named systematic variations. |
| `model.members(x)` | The output of every network separately, before any aggregation. |
| `model.uncertainty(x)` | The output with its uncertainty from the spread of the networks and of their weight samples. See [Uncertainty Quantification](uncertainty.md). |
| `model.density_ratio(x)` | $r(x) = s(x) / (1 - s(x))$ for a run that trained a classifier. See [the example](../examples/three_body_ratio/index.md). |
| `model["name"]` | A view returning one estimator. It shares the weights of `model`. |
| `model.plan` | A text description of the groups, their execution method and the aggregation of each estimator. |

The options of {py:func}`needle.load <needle.api.pseudo_model.load>`:

| Argument | Meaning |
| --- | --- |
| `estimator` | Load only this estimator (and the ones it requires). Default: every estimator no other estimator requires. |
| `device` | Where the weights live. Default: the first GPU if there is one, otherwise the CPU. |
| `execution` | `"auto"` (default), `"sequential"` or `"vectorized"`. See [below](#three-ways-to-execute). |
| `devices` | A number of GPUs, or a list of devices, to spread the networks over. |
| `chunk_size` | Upper limit on the number of networks vectorised in one call. |
| `root` | An aggregation that combines several output estimators into one tensor. |
| `samples`, `scale`, `seed` | Weight samples per network for a run trained with an uncertainty method, the scale of their covariance, and their seed. See [Uncertainty Quantification](uncertainty.md). |

The full signatures are in the [API reference](../api/needle_api/pseudo_model.rst).

## How it works

Loading and calling a pseudo-model runs through four stages. Reading and compiling happen once;
executing and aggregating happen on every call.

```{figure} ../diagrams/pseudo_model/stages.svg
:alt: The four stages of the pseudo-model
:width: 100%

The four stages of the pseudo-model.
```

### Read

{py:func}`needle.read_dag <needle.api.graph.read_dag>` parses the snapshot and the configuration
into plain dataclasses. A {py:class}`~needle.api.graph.Leaf` is one trained network: its four
coordinates and its checkpoint. An {py:class}`~needle.api.graph.EstimatorNode` holds the leaves of
one estimator in a fixed order together with its aggregation settings. A
{py:class}`~needle.api.graph.DAG` holds the estimators in dependency order.

You can use the reader on its own to inspect a run without loading any weights:

```python
dag = needle.read_dag("runs/my_run")
dag.sinks                     # estimators no other estimator requires: the outputs of the run
dag.estimators["ratio"].shape # (systematics, ensembles, folds), or None if the run is ragged
len(dag.leaves)               # number of trained networks
```

### Compile

Each checkpoint is loaded exactly as the training task built it. Every loaded network is then
*fingerprinted*: the class and plain attributes of every sub-module, and the name, shape and data
type of every parameter and buffer.

Networks with equal fingerprints form a *group*, regardless of which estimator, systematic, ensemble
member or fold they belong to. A group keeps one network as a template and stores the parameters of
all its $N$ members stacked along a new leading axis:

$$
W^{(\ell)} \in \mathbb{R}^{N \times d_\mathrm{out} \times d_\mathrm{in}} .
$$

Grouping by what a network *is* rather than by what it is *called* means a systematic variation
that changes the architecture simply ends up in a group of its own.

### Three ways to execute

A group can evaluate its $N$ members on an input in three ways.

```{figure} ../diagrams/pseudo_model/execution_methods.svg
:alt: Serial, vectorised and parallel execution
:width: 95%

The three ways a group of $N$ identical networks is evaluated. $B$ is the batch size.
```

Serial — `execution="sequential"`
: One ordinary forward call per member. The member modules are views into the stacked weights, so
  this costs no additional memory. It is the right method when a single network already keeps the
  device busy.

Vectorised — `execution="vectorized"`
: One call of `torch.vmap` over the stacked weights: every layer becomes a single batched operation
  over all members. It is the fastest method when the work per network is small. Its memory grows
  with $N$ times the batch size; if the device runs out of memory, the call is split into chunks of
  members.

Parallel — `devices=N`
: The members of each group are split into contiguous shards, one per device. The input is copied
  to every device, the shards run at the same time, and the outputs are gathered in member order.
  Each shard is itself a group, so with the vectorised or automatic method the networks are
  vectorised *within* each GPU.

With the default `execution="auto"` a group decides per batch size. The first time it sees a batch
size in a given power-of-two range, it times the serial method on a few members, measures the
memory the vectorised method needs, times the vectorised method, and keeps it only if it is at
least 10 % faster. The calibrating call returns a correct result, and the decisions are visible in
`model.plan`.

### Aggregate

All leaf outputs of an estimator are arranged in one tensor

$$
Y \in \mathbb{R}^{S \times E \times F \times B \times \cdots}
$$

with $S$ systematic variations, $E$ ensemble members and $F$ folds. The three aggregation levels
are then three reductions, each over one axis.

| Method | Aggregate of $n$ siblings | Spread |
| --- | --- | --- |
| `mean` | $\bar y = \frac{1}{n}\sum_i y_i$ | $\sigma = \sqrt{\frac{1}{n-1}\sum_i (y_i - \bar y)^2}$ |
| `sum` | $\sum_i y_i$ | $\sqrt{n}\,\sigma$ |
| `best` | $y_{i^\ast}$ with $i^\ast = \arg\min_i m_i$ | $0$ |

Here $m_i$ is the value of `metric_key` recorded by a `ModelCheckpoint` callback during training.
A run whose estimators are not rectangular, or that names a custom aggregation callable, is
aggregated by walking the tree with
{py:func}`~needle.api.aggregation.aggregate_siblings` instead.

## Which method is fastest

There is no fixed answer, which is why the default is to measure. The pattern from the benchmarks
(`benchmarks/pseudo_model/`) is:

| Workload | Fastest method |
| --- | --- |
| Many small networks, small or medium batches | Vectorised |
| Large batches of large networks, one GPU | Serial, or vectorised with little difference |
| Large batches, several GPUs available | Parallel |
| Small batches, several GPUs | One GPU: copying the batch to every device costs more than it saves |

For the 1000-network model of the [worked example](../examples/three_body_ratio/index.md) on Tesla
V100 cards:

| Batch (events) | Serial, 1 GPU | Vectorised, 1 GPU | Vectorised, 4 GPUs |
| ---: | ---: | ---: | ---: |
| 256 | 209 ms | 3.1 ms | 7.2 ms |
| 4 096 | 208 ms | 35 ms | 12 ms |
| 65 536 | 1 762 ms | 567 ms | 157 ms |

::: {admonition} Times exclude loading
:class: note
These are times per call with the model loaded and the input on the device. Loading the 1000
checkpoints took about 10 s.
:::

## Correctness

The sequential tree walk of {py:class}`needle.Estimator <needle.api.eval.Estimator>` is the
reference implementation. Every execution method of the pseudo-model is tested to agree with it,
on hand-built runs and on a run trained by the orchestrator.

## Known limitations

- **Every leaf network receives the same inputs.** Estimators that take different features cannot
  be evaluated in one call. Select them separately with `estimator=` and call each with its own
  inputs.
- **Leaf networks must return a tensor.** Tuples and dictionaries are not supported, and within an
  estimator all leaves must return the same shape.
- **Upstream estimators are not shared.** An estimator that requires another one is rebuilt with
  the upstream checkpoints, as in training. Upstream networks are not grouped or vectorised with
  the rest.
- **`return_std` returns only the outermost spread.** It does not propagate the spread of inner
  levels; for a run with a single systematic variation it is zero. Use `model.uncertainty(x)`,
  described in [Uncertainty Quantification](uncertainty.md).
- **The number of devices is your choice.** The automatic mode chooses between serial and
  vectorised execution, but not how many devices to use. With `devices=N` small workloads become
  slower.
- **The first call of each batch-size range is slow.** The automatic mode calibrates on it.
- **Checkpoints are trusted input.** They are read with `torch.load(..., weights_only=False)`,
  which can execute code. Load only runs you produced or trust.
