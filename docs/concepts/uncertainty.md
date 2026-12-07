# Uncertainty Quantification

A neural surrogate of a likelihood or a likelihood ratio is an estimate, and a scientific result
that uses it needs to know how far the estimate can be trusted. This is what the *ensemble* level
of the training graph is for. Training the same network many times improves the average slightly,
but its main product is the **spread**: a measurement, at every point $x$, of how much the answer
depends on things that were not meant to matter.

```python
import needle

model = needle.load("runs/my_run")
mean, std, within, between = model.uncertainty(x)
```

::: {admonition} In short
:class: tip

- {py:meth}`model.uncertainty(x) <needle.api.pseudo_model.PseudoModel.uncertainty>` returns the
  output of a run and its uncertainty from the spread of the networks. It works for every run.
- Setting `expands.ensembles.uncertainty.method: swag` in the config makes each training also fit a
  distribution over its weights. `needle.load` samples it, which widens what the spread can see.
- The methods handle weights by name and never look at what a network computes, so they apply to
  any neural surrogate: a classifier for a likelihood ratio, a flow or a diffusion model for a
  likelihood.
:::

The method is applied to the three-body example, and tested against its exact answer, in
[Three-Body Likelihood Ratio](../examples/three_body_ratio/index.md#step-8-uncertainty-with-swag).

## What can and cannot be measured

For a likelihood-ratio estimator the event-to-event randomness of the data is not an uncertainty
of the output: it is exactly what $r(x)$ describes. What is uncertain is the function $\hat r$
itself. Its error has several sources, and a method can only report the ones it varies.

| Source | What it is | Seen by |
| --- | --- | --- |
| Initialisation and optimisation | Two trainings on the same data end in different networks. | The spread between ensemble members |
| Weights not pinned down | Around one solution, many weight settings fit the data about equally well. | SWAG |
| Finite training sample | Another sample of the same size would give another network. | Folds, partly; bootstrap (not implemented) |
| Model choice | Architecture, training length and inputs limit what can be learned. All networks of a run share this error. | Nothing in a single run |

::: {admonition} A lower bound
:class: warning
An uncertainty built from the spread of networks cannot see an error that all networks share. Read
it as a lower bound on the error, and test it where an answer is known.
:::

## Turning it on

A method is turned on per estimator, on the ensemble level of its expansion:

```yaml
estimators:
  ratio:
    expands:
      ensembles:
        num: 10
        aggregation: {method: mean}
        uncertainty:
          method: swag        # null (default) turns it off
          samples: 20         # weight samples drawn per network by needle.load
          scale: 0.5          # multiplies the covariance of the posterior
          options:            # passed to the training callback of the method
            start_epoch: 15
            rank: 20
            lr: 3.0e-4
      folds: {num: 10, aggregation: {method: mean}}
```

| Key | Acts at | Meaning |
| --- | --- | --- |
| `method` | training | Name of a registered method. `null` trains as before. |
| `options` | training | Arguments of the method's training callback. |
| `samples` | loading | Weight samples per trained network. Default 20. |
| `scale` | loading | Multiplies the covariance the samples are drawn with. Default 0.5. |

`samples` and `scale` are defaults. They can be changed when the run is loaded, without retraining:

```python
model = needle.load("runs/my_run")                  # samples and scale from the config
model = needle.load("runs/my_run", samples=50)      # more samples per network
model = needle.load("runs/my_run", scale=1.0)       # a wider posterior
model = needle.load("runs/my_run", samples=0)       # the trained weights only
model = needle.load("runs/my_run", seed=1)          # other draws; the same seed gives the same model
```

The training graph does not change: there is still one task and one checkpoint per ensemble member
and fold. A run trained without a method loads exactly as before.

## How it works

An uncertainty method has two halves that meet in the checkpoint.

During training
: A Lightning callback observes the network and builds a *weight posterior*: a distribution over
  the parameters of that one network. It is written into the Lightning checkpoint under the key
  `uncertainty`, next to the trained weights.

At evaluation
: The posterior is read back and sampled. Each sample is a complete set of parameters, that is,
  one more network of the same architecture. The samples have the fingerprint of the network they
  were drawn for, so they join its group in the [pseudo-model](pseudo_model.md) as ordinary
  members and are evaluated serially, vectorised or across GPUs like any other.

```{figure} ../diagrams/pseudo_model/weight_samples.svg
:alt: Weight samples in the pseudo-model
:width: 95%

Every trained network (blue) is replaced by $M$ networks drawn from its posterior (yellow). Their
mean and variance describe that network; the mean and variance over the networks give the output
and its uncertainty.
```

### The uncertainty of the output

With weight samples the pseudo-model evaluates $N \times M$ networks: $M$ samples for each of the
$N$ trained networks (ensemble members times folds). `model.members(x)` gains a sample axis,
`[systematics, ensembles, folds, samples, batch, ...]`, and `model(x)` averages over it first.

{py:meth}`~needle.api.pseudo_model.PseudoModel.uncertainty` returns the mean, the total uncertainty
and its two parts. With $y_{nm}$ the output of sample $m$ of network $n$, and $\mu_n$, $\sigma_n^2$
their mean and variance over $m$:

$$
\sigma^2(x) =
\underbrace{\frac{1}{N}\sum_{n} \sigma_n^2(x)}_{\text{within}^2}
+ \underbrace{\operatorname{Var}_n\big[\mu_n(x)\big]}_{\text{between}^2}
$$

This is the variance of a mixture of $N$ Gaussians, one per trained network. *Within* is what one
training leaves open; *between* is how much independent trainings disagree. For a run without a
method, within is zero and the result is the spread between the networks.

| Returned | Meaning |
| --- | --- |
| `mean` | Average over every network and weight sample. |
| `std` | Total uncertainty, $\sqrt{\text{within}^2 + \text{between}^2}$. |
| `within` | Spread of the weight samples around their network, averaged over the networks. |
| `between` | Spread between the trained networks. |

Two properties to keep in mind:

- It is the spread of **one network** around the average, not the error of the average. It does
  not shrink as networks are added; more networks make it better determined.
- The statistics are taken on whatever the networks return. Pass `transform` to apply a function
  first, for example to get the uncertainty of $\log r(x)$ from classifier scores:

```python
mean, std, within, between = model.uncertainty(x, transform=needle.log_density_ratio)
```

### Cost

Evaluation costs $N \times M$ forward passes. For a fixed budget, more networks with fewer samples
each is the better split: within is an average over networks, so a handful of samples per network
suffices, while between needs enough networks to estimate a variance.

## SWAG

Stochastic Weight Averaging-Gaussian
([Maddox et al., 2019](https://arxiv.org/abs/1902.02476)) reads the uncertainty of the weights off
the path of the optimiser. Towards the end of training, with the learning rate held constant,
stochastic gradient descent no longer converges: it moves around a solution, further in directions
the data constrain weakly. SWAG records the weights $\theta_i$ once per epoch during this phase and
keeps three statistics of them:

- the running mean $\bar\theta$,
- a variance per weight, $\Sigma_\mathrm{diag} = \overline{\theta^2} - \bar\theta^2$,
- the last $K$ deviations $D = [\theta_i - \bar\theta_i]$, a $d \times K$ matrix for $d$ weights.

The weights are taken to follow a Gaussian,

$$
\theta \sim \mathcal{N}\Big(\bar\theta,\; s\,\big(\Sigma_\mathrm{diag} + \tfrac{1}{K-1} D D^\top\big)\Big),
$$

and a sample needs no $d \times d$ matrix:

$$
\theta = \bar\theta + \sqrt{s}\,\Big(\Sigma_\mathrm{diag}^{1/2} z_1 + \tfrac{1}{\sqrt{K-1}} D z_2\Big),
\qquad z_1 \sim \mathcal{N}(0, I_d),\; z_2 \sim \mathcal{N}(0, I_K).
$$

The diagonal term lets every weight vary on its own; the low-rank term moves the weights together
in the $K$ directions the optimiser explored last. $s$ is the `scale`.

The options of the {py:class}`~needle.ml.uncertainty.swag.SWAG` callback:

| Option | Meaning |
| --- | --- |
| `start_epoch` | First epoch whose weights are recorded, counted from 0. A number between 0 and 1 is a fraction of the training length. Earlier epochs are ordinary training. Default 0.75. |
| `rank` | Number $K$ of deviations kept. 0 keeps only the variance per weight. Default 20. |
| `lr` | Learning rate held from `start_epoch` on, overriding the scheduler of the model. Without it the scheduler stays in charge. |

::: {admonition} The width is a choice
:class: warning
The spread of the recorded weights is set by the noise of the optimiser, and therefore by `lr` and
the batch size, not only by the data. A larger `lr` gives a wider posterior, and so does a larger
`scale`. SWAG does not fix either number. Check your choice against something known: a validation
sample with a known answer, or a closure test.
:::

`SWAGPosterior` can also be used on its own, outside the orchestrator:

```python
from needle.ml.uncertainty import SWAGPosterior

posterior = SWAGPosterior(rank=20)
for _ in range(epochs):
    train_one_epoch(network)
    posterior.update(network)

weights = posterior.sample(scale=0.5)                  # {name: tensor}
y = torch.func.functional_call(network, weights, (x,))
```

## Adding a method

A method is two classes, registered under a name:

```python
from needle.ml.uncertainty import UncertaintyCallback, WeightPosterior, register

class MyPosterior(WeightPosterior):
    method = "mine"
    def mean(self): ...                                  # {name: tensor}
    def sample(self, generator=None, scale=1.0): ...     # {name: tensor}
    def state_dict(self): ...
    @classmethod
    def from_state_dict(cls, state): ...
    def subset(self, prefix): ...

class MyCallback(UncertaintyCallback):
    @property
    def posterior(self): ...                             # stored in every checkpoint

register("mine", MyCallback, MyPosterior)                # now valid as `uncertainty.method: mine`
```

Nothing else changes: the training task builds the callback from the config, and the pseudo-model
samples whatever posterior it finds in the checkpoints. The full interface is in the
[API reference](../api/needle_ml/uncertainty/index.rst).

## Known limitations

- **The uncertainty is a lower bound.** An error that all networks of a run share is invisible to
  it.
- **The width of the SWAG posterior is a choice**, see above. NEEDLE does not calibrate it.
- **Batch normalisation.** A network with batch normalisation needs its running statistics
  recomputed for every sampled set of weights. This is not done; the pseudo-model warns when it
  samples such a network.
- **Optimiser.** SWAG was formulated for stochastic gradient descent with momentum. The worked
  example trains with Adam and reports what was measured.
- **No finite-sample term.** All samples of a network come from one training on one dataset. A
  bootstrap of the training events would add that source and is not implemented.
