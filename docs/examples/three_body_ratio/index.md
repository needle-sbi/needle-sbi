# Three-Body Likelihood Ratio

This example follows one complete analysis, from simulated events to a validated result: 1000
classifiers are trained by the orchestrator, loaded as one [pseudo-model](../../concepts/pseudo_model.md),
and shown to estimate a likelihood ratio.

**Location:** `examples/three_body_ratio/`

Every number on this page was produced by the run described here: 1000 networks trained on the
DESY NAF, evaluated on a Tesla P100 and, for the multi-GPU comparison, on four Tesla V100 cards.

## Quick start

```bash
cd examples/three_body_ratio

# 1. data (generate.py needs the three_body_decay simulator, to_parquet.py the NEEDLE environment)
python generate.py --output data/ --n-train 250000 --n-test 100000
python to_parquet.py --input data/ --output data/

# 2. train 100 ensemble members x 10 folds
python train.py --data data/ --results runs/three_body_ratio --workers 20

# 3. load the run as one model, check it and draw the figures
python evaluate.py --results runs/three_body_ratio \
    --test data/three_body_ratio_test.parquet --output figures/
```

::: {admonition} A smaller run
:class: tip
`python train.py --ensembles 2 --folds 5 ...` trains 10 networks in a few minutes and is enough to
try every step below.
:::

## The task

Consider two hypotheses, $y=0$ and $y=1$, for how events $x$ are distributed. A classifier trained
with binary cross-entropy on equally many events of each converges to

$$
s(x) = \frac{p(x\,|\,y=1)}{p(x\,|\,y=0) + p(x\,|\,y=1)} ,
$$

and the likelihood ratio follows from the *ratio trick*:

$$
r(x) = \frac{p(x\,|\,y=1)}{p(x\,|\,y=0)} = \frac{s(x)}{1 - s(x)} .
$$

The ratio is an importance weight. Since $p(x\,|\,y=1) = r(x)\,p(x\,|\,y=0)$, weighting each event
of a $y=0$ sample by $r(x)$ gives a sample distributed according to $y=1$. The example checks
exactly this statement, event by event and in distributions.

### The two hypotheses

Both describe the decay of a particle of mass $M = 1.864$ GeV into three particles of mass
$0.139$ GeV. Because the masses are identical, both hypotheses populate the same phase space, so
the ratio is finite everywhere. They differ in their resonances:

| | Resonances (channel: mass, width in GeV) | Relative phases |
| --- | --- | --- |
| $y=0$ | $s_{12}$: 0.77, 0.15 · $s_{23}$: 0.98, 0.07 | $0,\ 0$ |
| $y=1$ | $s_{12}$: 0.77, 0.15 · $s_{23}$: 0.98, 0.07 · $s_{13}$: 0.98, 0.07 | $0,\ \pi/2,\ \pi$ |

An event is the twelve numbers $(E, p_x, p_y, p_z)$ of the three decay products. The simulator also
evaluates the exact density of any event under either hypothesis, so the exact $r(x)$ is known and
the learned one can be compared with it. The exact $\log r$ ranges from about $-7$ to $+6$ over the
sample: the hypotheses overlap everywhere but differ strongly.

## Step 1: prepare the data

The simulator returns events with importance weights. `generate.py` resamples them into unweighted
events, mixes the two classes, and stores the exact log-densities of both hypotheses with every
event. `to_parquet.py` then writes the layout NEEDLE reads.

The result is a training file of 500 000 events (250 000 per hypothesis) in ten row groups, and an
independent test file of 200 000 events. NEEDLE reads each row group as a partition, and the
$k$-fold split is made of contiguous event ranges, which is why the classes are shuffled together
before writing.

## Step 2: describe the run

The configuration names one estimator and how often it is trained.

```yaml
# conf/config.yaml
results_path: "runs/three_body_ratio"

estimators:
  ratio:
    model: ratio_classifier        # conf/models/ratio_classifier.yaml
    datamodule: padded             # conf/datamodules/padded.yaml
    dataset: three_body_ratio      # conf/datasets/three_body_ratio.yaml
    trainer: default               # conf/trainers/default.yaml
    expands:
      ensembles: {num: 100, aggregation: {method: mean}}
      folds:     {num: 10,  aggregation: {method: mean}}
```

```yaml
# conf/models/ratio_classifier.yaml
_target_: needle.ml.lightning.models.ratio_classifier.RatioClassifierModule
hidden_dim: 64
n_hidden: 4
lr: 0.002
lr_decay: 0.8
```

Each network
({py:class}`~needle.ml.lightning.models.ratio_classifier.RatioClassifier`) has four hidden layers
of 64 units and is trained for 15 epochs. An ensemble member is an independently initialised
network; a fold holds out a different tenth of the events for validation. The product is
$100 \times 10 = 1000$ trainings. Scaling the example up or down is a matter of changing these two
numbers.

## Step 3: run the orchestrator

One call starts everything. `MainTask` resolves the configuration, builds the graph below and runs
it.

```python
import needle

needle.run(
    "MainTask",
    config_file="conf/config.yaml",
    results_path="runs/three_body_ratio",
    workers=20,     # training tasks run at the same time
)
```

The same run can be started from a shell with either backend:

```bash
b2luigi run MainTask --config-file conf/config.yaml \
    --results-path runs/three_body_ratio --workers 20

law run needle.tasks.law.main.MainTask --config-file conf/config.yaml \
    --results-path runs/three_body_ratio --workers 20 --local-scheduler
```

`train.py` wraps the first form and sets the data path. The orchestrator skips tasks whose outputs
exist, so an interrupted run continues where it stopped.

```{figure} ../../diagrams/pseudo_model/three_body_dag.svg
:alt: The graph executed in this example
:width: 100%

The graph executed in this example. `F` is a `FoldTask` and `T` a `TrainingTask`. Blue nodes train
a network. Orange nodes train nothing: each one becomes an aggregation point of the pseudo-model,
where the outputs arriving from below are averaged. In total 1000 networks are trained and 2103
tasks are scheduled.
```

The 1000 trainings took 4.5 hours with 20 local workers on one 20-core node, training on the CPU.
Each checkpoint records its validation loss; over the 1000 checkpoints it is 0.5787 with a spread
of 0.0017, against 0.5775 for the exact ratio.

When the last training has finished, `MainTask` writes `dag_snapshot.json`. The run directory now
contains 1000 checkpoints:

```text
runs/three_body_ratio/
├── config.yaml
├── dag_snapshot.json                  1000 entries
└── est__ratio/syst__nominal/
    ├── ensem__0/
    │   ├── fold__0/model.ckpt
    │   ├── ...
    │   └── fold__9/model.ckpt
    ├── ...
    └── ensem__99/                     10 folds each
```

## Step 4: load the run as one model

From here on the orchestrator is no longer involved.

```python
import needle

model = needle.load("runs/three_body_ratio")
print(model.plan)
```

```text
PseudoModel(.../three_body_ratio) on cuda:0, execution='auto'
  group 0: 1000 x RatioClassifier (13,377 parameters each) via auto (batch 16384-32767: vmap, chunks of 499)
  estimator 'ratio': 1000 models [systematics x ensembles x folds = 1x100x10] in group(s) [0]; folds: mean, ensembles: mean, systematics: mean
```

All 1000 networks have the same fingerprint, so they form a single group. The plan also shows the
inverted graph: ten folds are averaged into each ensemble member, and one hundred members into the
estimator.

Using the model is one line per quantity:

```python
s = model(x)                    # classifier score, shape [batch, 1]
r = model.density_ratio(x)      # r(x) = s / (1 - s)
per_network = model.members(x)  # [1, 100, 10, batch, 1]: every network separately
```

Here `x` is a tensor of shape `[batch, 12]` holding the four-vectors. The networks carry their own
input standardisation, so raw values are passed.

## Step 5: check that the combined networks do their job

`evaluate.py` loads the run, evaluates the 200 000 test events and draws the figures below. The
test events were not used in any training.

### Reweighting one hypothesis into the other

This is the direct test of $p(x|y=1) = r(x)\,p(x|y=0)$. The blue histogram is the $y=0$ sample and
the orange one the $y=1$ sample. The green points are the $y=0$ events again, each weighted by the
pseudo-model's $r(x)$. They follow the orange histogram, including the resonance in $m^2_{13}$ that
is absent from $y=0$ altogether.

```{figure} figures/closure_marginals.png
:alt: Reweighted marginal distributions
:width: 100%

Events of $y=0$ weighted by the learned ratio (green) reproduce the distributions of $y=1$ (orange)
in the three invariant masses and in the energy of the first particle. Lower panels: ratio to the
$y=1$ histogram; grey uses the exact $r(x)$ and shows the best any estimator could do with this
sample.
```

The same test on the Dalitz plane shows the full structure of the decay. The reweighted sample
acquires the diagonal band of the $s_{13}$ resonance and loses the excess at the crossing of the
two original bands.

```{figure} figures/closure_dalitz.png
:alt: Reweighted Dalitz plane
:width: 100%

Dalitz plane of the two hypotheses and of the reweighted $y=0$ sample. Right: ratio of the
reweighted sample to the $y=1$ sample on a coarser grid, for bins with at least 50 events.
```

A $\chi^2$ per bin between the reweighted $y=0$ sample and the $y=1$ sample on the Dalitz plane
summarises the agreement:

| Weight applied to the $y=0$ events | $\chi^2$ per bin | Effective sample size |
| --- | ---: | ---: |
| none | 40.70 | 100 % |
| one network | 1.54 | 14 % |
| pseudo-model (1000 networks) | 1.54 | 14 % |
| exact $r(x)$ | 1.19 | 11 % |

The effective sample size, $(\sum_i w_i)^2 / \sum_i w_i^2$ as a fraction of the number of events,
is the price of reweighting: it is set by how different the hypotheses are, and the exact ratio
pays it too.

### Event by event

The learned $\log r(x)$ follows the exact one with a correlation of 0.990. It flattens where the
exact ratio is very small, below $\log r \approx -2.5$: these are regions that $y=1$ almost never
populates, so the classifier sees few examples there. The single network shown flattens in the same
way, and so does the average: this error is shared and does not average out.

```{figure} figures/ratio_vs_truth.png
:alt: Learned against exact log-ratio
:width: 90%

Learned against exact $\log r(x)$ for the test events, for one network and for the pseudo-model.
The orange line is perfect agreement.
```

### What combining networks buys here

Averaging random subsets of the ensemble shows how the accuracy depends on the number of networks.
A single network has an error on $\log r$ of 0.212 at the median, and between 0.200 and 0.219 for
the central 68 % of networks. Averaging brings this to 0.198, a reduction of about 7 %, and removes
the dependence on which networks were drawn. The gain is reached with about ten networks; from ten
to 1000 the curve is flat.

```{figure} figures/accuracy_vs_networks.png
:alt: Accuracy against the number of networks averaged
:width: 85%

Accuracy against the number of networks averaged. Line: median over random subsets of the ensemble;
band: 16th to 84th percentile.
```

::: {admonition} A thousand networks are not more accurate than ten here
:class: important
A fortunate single network can match the average: the one drawn for the figure and the table above
has an error of 0.193. The networks agree closely (their scores differ by 0.0095 on average), while
the error that remains after averaging is common to all of them. It comes from the architecture,
the training length and the small number of events where one hypothesis is rare, and averaging can
only remove the part of an error that differs from network to network.

What the ensemble does deliver is a result that does not depend on the luck of one initialisation
or of one held-out tenth of the data, and, through `model.members(x)`, a measurement of how large
that dependence is.
:::

## Step 6: the execution methods on this run

The same 1000-network model was timed with each [execution method](../../concepts/pseudo_model.md#three-ways-to-execute)
on a Tesla P100 (16 GB), with the input already on the device. Times are milliseconds per call, the
median of five calls after two warm-up calls.

| Method | 256 events | 4 096 events | 65 536 events |
| --- | ---: | ---: | ---: |
| Serial | 219.4 | 219.6 | 1372.1 |
| Vectorised | 5.5 | 74.1 | 1185.6 |
| Auto | 5.2 | 73.7 | 1186.1 |

For small batches the serial method pays for 1000 separate forward calls, while the vectorised
method evaluates all networks in one call. At 65 536 events the two are close: on this card the
device is saturated either way. At that size the activations of 1000 networks do not fit in the
16 GB of the card in one vectorised call, so the call is split into chunks of networks. The
automatic mode follows the faster method at each batch size.

```{figure} figures/execution_methods.png
:alt: Time per call for each execution method
:width: 60%

Time per call of the pseudo-model of this run for each execution method on one Tesla P100.
```

## Step 7: the same run on several GPUs

Passing `devices=` splits the networks into one shard per GPU. With the vectorised or automatic
method the networks are vectorised *within* each GPU while the GPUs work at the same time.

```python
model = needle.load("runs/three_body_ratio", devices=4)
s = model(x)        # same result, same member order
```

`time_devices.py` loads the same run with each method on one, two and four cards of a node with
four Tesla V100 (32 GB). The one-card rows are the baseline on the same hardware. Times are
milliseconds per call; the outputs of all nine configurations agree to $2\times10^{-7}$.

| Method | GPUs | 256 | 1 024 | 4 096 | 16 384 | 65 536 | 131 072 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 1 | 209 | 209 | 208 | 465 | 1762 | 3470 |
| | 2 | 189 | 186 | 181 | 235 | 886 | 1744 |
| | 4 | 273 | 277 | 284 | 261 | 447 | 880 |
| Vectorised | 1 | 3.1 | 9.2 | 35.3 | 140 | 567 | 1133 |
| | 2 | 6.3 | 6.8 | 19.8 | 75.8 | 295 | 576 |
| | 4 | 7.2 | 7.5 | 11.8 | 38.7 | 157 | 332 |
| Auto | 1 | 3.0 | 9.2 | 35.3 | 141 | 566 | 1133 |
| | 2 | 5.9 | 6.4 | 19.3 | 72.6 | 287 | 575 |
| | 4 | 8.1 | 7.7 | 12.0 | 39.5 | 153 | 295 |

```{figure} figures/execution_devices.png
:alt: Time per call on one, two and four GPUs
:width: 100%

Time per call of the pseudo-model of this run on one, two and four Tesla V100 cards, for each
execution method.
```

- **Vectorising across GPUs scales once one card is busy.** From 16 384 events upwards four cards
  are 3.6 to 3.8 times faster than one, and two cards 1.9 to 2.0 times.
- **Small batches become slower.** Copying the batch to every card and collecting the outputs costs
  6 to 8 ms per call. At 256 events one card needs 3 ms, so four cards are 2.7 times slower. The
  break-even is near 1 000 events for this model.
- **On this card vectorising pays at every batch size.** On one V100 the vectorised method is 68
  times faster than the serial one at 256 events and still 3 times faster at 131 072.

Loading the run, which the timings exclude, took about 10 s for 1000 checkpoints once the files were
in the file-system cache, and about a minute the first time.

## Files of the example

| File | Purpose |
| --- | --- |
| `generate.py` | Simulate the two hypotheses and store the exact log-densities |
| `to_parquet.py` | Write the events in the layout NEEDLE reads |
| `conf/` | Hydra configuration of the run |
| `train.py` | Start the orchestrator |
| `evaluate.py` | Load the pseudo-model, compute the closure tests and draw the figures |
| `time_devices.py` | Time each execution method on one and several GPUs |
