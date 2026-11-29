# Three-Body Likelihood Ratio

This example follows one complete analysis, from simulated events to a validated result: 1000
classifiers are trained by the orchestrator, loaded as one [pseudo-model](../../concepts/pseudo_model.md),
and shown to estimate a likelihood ratio. It then asks what the many networks are for, which is the
[uncertainty](../../concepts/uncertainty.md) of that estimate, tests the uncertainty against the
exact answer, and repeats the example with SWAG.

**Location:** `examples/three_body_ratio/`

Every number on this page was produced by the runs described here: 1000 networks (steps 1 to 7)
and 100 networks with SWAG (step 8), trained on the DESY NAF, evaluated on a Tesla P100 and, for
the multi-GPU comparison, on four Tesla V100 cards.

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

# 4. the same with an uncertainty method: 10 x 10 networks, each with a SWAG posterior
python train.py --data data/ --results runs/three_body_ratio_swag --workers 20 \
    --ensembles 10 --folds 10 --epochs 35 --uncertainty swag --swag-start 15 --swag-lr 3e-4
python evaluate.py --results runs/three_body_ratio_swag \
    --test data/three_body_ratio_test.parquet --output figures_swag/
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

This is the direct test of $p(x|y=1) = r(x)\,p(x|y=0)$, one observable per figure. In each upper
pane the solid blue histogram is the $y=0$ sample and the dashed red one the $y=1$ sample. The black
points are the $y=0$ events again, each weighted by the pseudo-model's $\hat r(x)$. They follow the
red histogram, including the resonance in $m^2_{13}$ that is absent from $y=0$ altogether.

The two lower panes are ratios to the $y=1$ histogram:

- **Middle:** the $y=0$ sample itself, that is, how different the two hypotheses are: more than a
  factor of four at the $m^2_{13}$ resonance.
- **Bottom:** the reweighted sample, on a much finer scale, together with the same quantity computed
  with the exact $r(x)$ (dotted), which is the best any estimator could do with this sample.

::::{grid} 2
:gutter: 2

:::{grid-item}
```{image} figures/closure_m12.png
:alt: Closure in m12 squared
```
:::
:::{grid-item}
```{image} figures/closure_m23.png
:alt: Closure in m23 squared
```
:::
:::{grid-item}
```{image} figures/closure_m13.png
:alt: Closure in m13 squared
```
:::
:::{grid-item}
```{image} figures/closure_E1.png
:alt: Closure in the energy of the first particle
```
:::
::::

::: {admonition} Reading the bands
:class: note
The points carry no error bars. The **grey band** around one is the statistical uncertainty of the
plotted ratio, from both samples: a point inside the band agrees with one. The **ochre band** adds
the uncertainty of the estimate itself, from the spread of the 1000 networks
([Uncertainty Quantification](../../concepts/uncertainty.md)): every network reweights the sample,
and the band is the spread of the resulting histograms. It is barely visible outside the grey one.
With this test sample, the statistical uncertainty of the closure test is larger than the
disagreement between the networks.
:::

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
The dashed line is perfect agreement.
```

### What the many networks are for

Random subsets of the ensemble answer two questions: how accurate is their average, and what do
they say about its uncertainty.

```{figure} figures/networks.png
:alt: Accuracy of the mean and stability of the uncertainty against the number of networks
:width: 100%

Random subsets of the 1000 networks. (a) Error of their average. (b) Their spread, as an estimate
of the uncertainty of $\log \hat r$, averaged over the test events. Lines: median over subsets;
bands: 16th to 84th percentile. (c) Scatter of that estimate between subsets for single events,
relative to its value from all networks, with the expectation for a standard deviation estimated
from $N$ values.
```

The average improves a little (a)
: A single network has an error on $\log r$ of 0.212 at the median, and between 0.200 and 0.219 for
  the central 68 % of networks. Averaging brings this to 0.198, a reduction of about 7 %. The gain is
  reached with about ten networks; from ten to 1000 the curve is flat. A fortunate single network can
  match the average: the one drawn for the figure and the table above has an error of 0.193.

The uncertainty is what the networks add (b)
: One network gives one number per event and no indication of how much to trust it. Several
  networks give a spread: an estimate $\hat\sigma(x)$ of how much the answer depends on the
  initialisation and on the held-out tenth of the data. Averaged over the test events it is 0.056 in
  $\log r$. With two networks the estimate is low by a fifth and scatters widely; from about ten
  networks its average is stable.

A large ensemble makes the uncertainty precise (c)
: The uncertainty of a *single* event is what an analysis uses. Its relative precision follows
  $1/\sqrt{2(N-1)}$: ten networks determine it to 24 %, one hundred to 7 %. This, and not the accuracy
  of the mean, is the return on a large ensemble, and it keeps growing where panel (a) is flat.

### Does the uncertainty cover the error?

Because the exact ratio is known here, the uncertainty can be tested. The pull
$(\log\hat r - \log r)/\hat\sigma$ of every test event should follow a unit Gaussian if
$\hat\sigma$ describes the error.

::::{grid} 2
:gutter: 2

:::{grid-item}
```{image} figures/uncertainty_pull.png
:alt: Pull of the log-ratio with the ensemble spread as uncertainty
```
:::
:::{grid-item}
```{image} figures/uncertainty_calibration.png
:alt: Predicted uncertainty against observed error
```
:::
::::

It does not quite. The central 68 % of the pulls span $\pm 1.62$ instead of $\pm 1$, and 45 % of
the events lie within one $\hat\sigma$ of the exact value instead of 68 %. Grouping the events by
their predicted uncertainty (right) shows that it ranks events correctly: where it is larger, the
error is larger. Over most of its range it is low by a factor of about 1.5.

::: {admonition} An ensemble uncertainty is a lower bound
:class: important
The networks share an architecture, a training length and, apart from one tenth each, a training
sample. The error from these is common to all of them: averaging cannot remove it and the spread
cannot see it. Report an ensemble uncertainty as a lower bound unless it has been checked, as here.
[Step 8](#step-8-uncertainty-with-swag) applies a method that widens what the spread sees.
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

## Step 8: uncertainty with SWAG

Steps 1 to 7 used a plain ensemble: its uncertainty is the spread between independently trained
networks, and step 5 found that it covers the error only partly. This step repeats the example with
the first [uncertainty method](../../concepts/uncertainty.md) turned on, so that every network also
carries a distribution over its own weights.

### Training

Nothing changes in the configuration files. The method is turned on by overrides, which `train.py`
sets from its arguments:

```bash
python train.py --data data/three_body_ratio_train.parquet \
    --results runs/three_body_ratio_swag --ensembles 10 --folds 10 --workers 20 \
    --epochs 35 --uncertainty swag --swag-start 15 --swag-lr 3e-4 --swag-rank 20
```

which is the same as writing in `conf/config.yaml`:

```yaml
estimators:
  ratio:
    trainer_override: {max_epochs: 35}
    expands:
      ensembles:
        num: 10
        uncertainty:
          method: swag
          samples: 20
          options: {start_epoch: 15, lr: 3.0e-4, rank: 20}
      folds: {num: 10}
```

The first 15 epochs are the training of the previous steps. For 20 further epochs the learning rate
is held at $3\times10^{-4}$ and SWAG records the weights after each. The run trains 100 networks
instead of 1000: with 20 weight samples each, the pseudo-model evaluates 2000 networks. Step 5
showed that ten networks already fix the mean and one hundred determine the spread to 7 %. The run
took 56 minutes with 20 workers.

### Choosing the learning rate

The width of a SWAG posterior follows the learning rate held while it records. Three values were
tried on small runs of four networks, and judged by the pull against the exact ratio:

| SWAG learning rate | within | between | total $\hat\sigma$ | pull width | within $1\hat\sigma$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| $1\times10^{-4}$ | 0.025 | 0.082 | 0.087 | 1.46 | 52 % |
| $3\times10^{-4}$ | 0.050 | 0.080 | 0.097 | 1.12 | 62 % |
| $1\times10^{-3}$ | 0.092 | 0.071 | 0.121 | 0.82 | 76 % |

These are averages over 50 000 test events for two ensemble members and two folds; with two folds
each network saw half of the training events, so the numbers are not comparable to the full runs.
$3\times10^{-4}$ was chosen as the value whose pull width is closest to one.

::: {admonition} This choice used the exact ratio
:class: warning
An analysis without an exact answer has to choose the learning rate, or the `scale`, on a closure
test of its own.
:::

### Loading

The run loads like any other. The plan shows the weight samples, and `members` has one more axis:

```python
model = needle.load("runs/three_body_ratio_swag")
print(model.plan)
```

```text
PseudoModel(.../three_body_ratio_swag) on cuda:0, execution='auto'
  group 0: 2000 x RatioClassifier (13,377 parameters each) via auto (batch 4096-8191: vmap; ...)
  estimator 'ratio': 100 models [systematics x ensembles x folds = 1x10x10] x 20 weight samples (swag)
    in group(s) [0]; folds: mean, ensembles: mean, systematics: mean
```

```python
per_network = model.members(x)     # [1, 10, 10, 20, batch, 1]
mean, std, within, between = model.uncertainty(x, transform=needle.log_density_ratio)
```

### Does it cover the error now?

The test of step 5, once with the spread between the 100 networks alone and once with the weight
samples included:

| Uncertainty of $\log\hat r$ | mean $\hat\sigma$ | pull width | within $1\hat\sigma$ | within $2\hat\sigma$ |
| --- | ---: | ---: | ---: | ---: |
| Step 5: spread between 1000 networks | 0.056 | 1.62 | 45 % | 78 % |
| This run: spread between 100 networks | 0.049 | 1.77 | 42 % | 73 % |
| This run: with SWAG weight samples | 0.073 | 1.17 | 60 % | 92 % |
| *An exact uncertainty* | | *1.00* | *68 %* | *95 %* |

The pull width is half the range that holds the central 68 % of the pulls. Within a network the
weight samples spread by 0.052 on average, about as much as the networks differ from each other
(0.049). Adding the two in quadrature brings the pull width from 1.77 to 1.17.

::::{grid} 2
:gutter: 2

:::{grid-item}
```{image} figures/swag_uncertainty_pull.png
:alt: Pull of the log-ratio with and without SWAG weight samples
```
:::
:::{grid-item}
```{image} figures/swag_uncertainty_calibration.png
:alt: Predicted uncertainty against observed error with and without SWAG weight samples
```
:::
::::

The calibration curve (right) lies above the diagonal by a factor of about 1.5 for the spread
between networks, and follows it over most of its range once the weight samples are included.

Three reservations belong with this result:

- **It still undercovers, most where it matters most.** 60 % is not 68 %. For the 4 % of events with
  the largest predicted uncertainty the observed error is three times the prediction. The tails of
  the pull distribution are heavier than Gaussian: its root-mean-square is 1.37.
- **The agreement was tuned.** The learning rate was chosen with the exact ratio in hand, and the
  scale has the same effect (table below). Neither number comes from the method. What the method
  contributes is the *shape*: where the uncertainty is larger and how the weights move together.
- **The error common to all networks is still not seen.** SWAG widens the spread around each
  solution. It does not vary the architecture or the training sample.

The scale can be changed when loading, `needle.load(..., scale=1.0)`, without retraining (first
50 000 test events):

| Scale | mean $\hat\sigma$ | pull width | within $1\hat\sigma$ | within $2\hat\sigma$ | RMSE of $\log\hat r$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.125 | 0.057 | 1.51 | 48 % | 81 % | 0.177 |
| 0.25 | 0.062 | 1.36 | 53 % | 86 % | 0.177 |
| 0.5 | 0.072 | 1.16 | 60 % | 92 % | 0.177 |
| 1 | 0.089 | 0.95 | 70 % | 97 % | 0.178 |
| 2 | 0.114 | 0.73 | 83 % | 99 % | 0.179 |
| 4 | 0.154 | 0.55 | 93 % | 99 % | 0.181 |

### What it costs in accuracy

The same checkpoints can be read in three ways, which separates the effect of the longer training
from that of the sampling:

| Networks averaged | RMSE of $\log\hat r$ |
| --- | ---: |
| Step 5: 1000 networks, 15 epochs | 0.198 |
| This run, trained weights (`samples=0`) | 0.176 |
| This run, SWAG means (`samples=1, scale=0`) | 0.180 |
| This run, 20 weight samples per network | 0.181 |

The run is more accurate than that of step 5 because it trained for 20 more epochs at a learning
rate that the decaying schedule of step 5 had long left behind; this is a statement about the
training recipe of the example, not about SWAG. Averaging over weight samples instead of using the
trained weights costs 3 % in accuracy.

### The uncertainty in the closure test

The $m^2_{13}$ closure figure for this run: the ochre band, the uncertainty of the reweighted
histogram from all 2000 networks, is now visible outside the statistical one.

```{figure} figures/swag_closure_m13.png
:alt: Closure in m13 squared for the SWAG run
:width: 55%

Closure in $m^2_{13}$ for the SWAG run. The network uncertainty includes the weight samples.
```

```{figure} figures/swag_networks.png
:alt: Accuracy and uncertainty against the number of networks for the SWAG run
:width: 100%

As the networks figure of step 5, for subsets of the 100 networks, each with its 20 weight samples.
A single network has an uncertainty of its own, the spread of its samples.
```

::: {admonition} Summary
:class: tip
Many networks change the mean little and are worth training for the uncertainty: one hundred
determine it to 7 % per event. The spread between them is a lower bound that covered 45 % of events
where 68 % were due. With SWAG posteriors, at a learning rate chosen on this closure test, the
uncertainty of the pseudo-model output covered 60 %, at the cost of twenty more training epochs and
twenty times as many forward passes per network.
:::

## Files of the example

| File | Purpose |
| --- | --- |
| `generate.py` | Simulate the two hypotheses and store the exact log-densities |
| `to_parquet.py` | Write the events in the layout NEEDLE reads |
| `conf/` | Hydra configuration of the run |
| `train.py` | Start the orchestrator, optionally with an uncertainty method |
| `evaluate.py` | Load the pseudo-model, compute the closure tests, test the uncertainty and draw the figures |
| `time_devices.py` | Time each execution method on one and several GPUs |
