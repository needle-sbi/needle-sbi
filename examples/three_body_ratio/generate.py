"""Generate the two three-body-decay hypotheses of the likelihood-ratio walk-through.

Run in an environment that has the ``three_body_decay`` simulator installed (it needs ``vegas``,
which NEEDLE does not depend on)::

    python generate.py --output data/ --n-train 250000 --n-test 100000

Both hypotheses describe the same decay ``M -> m1 m2 m3`` with identical masses, so they populate
the same phase space, and differ only in their resonance content:

- ``y = 0``: two resonances, in ``s12`` and ``s23``, in phase.
- ``y = 1``: the same two with a relative phase of ``pi/2``, plus a third one in ``s13``.

The simulator returns events drawn from its VEGAS proposal together with importance weights. They
are resampled here into unweighted events, so that a classifier can be trained without weights.
For every event the exact densities under both hypotheses are stored, which gives the true
likelihood ratio ``r(x) = p(x | y=1) / p(x | y=0)`` the trained networks are compared against.

Writes ``<output>/three_body_ratio_{train,test}.npz`` with the arrays ``events`` (N, 3, 4),
``label`` (N,), ``logp0`` and ``logp1`` (N,), and ``<output>/three_body_ratio_meta.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from three_body_decay import log_p_12d, resample_iid, weighted_generation

MASSES = {"M": 1.864, "m1": 0.139, "m2": 0.139, "m3": 0.139}

HYPOTHESES = {
    0: [
        {"channel": "s12", "mass": 0.77, "width": 0.15, "weight": 1.0, "phase": 0.0, "sign": 1},
        {"channel": "s23", "mass": 0.98, "width": 0.07, "weight": 1.0, "phase": 0.0, "sign": 1},
    ],
    1: [
        {"channel": "s12", "mass": 0.77, "width": 0.15, "weight": 1.0, "phase": 0.0, "sign": 1},
        {"channel": "s23", "mass": 0.98, "width": 0.07, "weight": 1.0, "phase": np.pi / 2, "sign": 1},
        {"channel": "s13", "mass": 0.98, "width": 0.07, "weight": 1.0, "phase": np.pi, "sign": 1},
    ],
}


def sample(label: int, n_events: int, oversampling: int, rng: np.random.Generator) -> np.ndarray:
    """`n_events` unweighted events of hypothesis `label`, shape (n_events, 3, 4)."""
    events, _, _, _, truth = weighted_generation(
        **MASSES, resonances=HYPOTHESES[label], n_events=n_events * oversampling, nitn=15, neval=20000
    )
    four_vectors = np.array([[event[name] for name in ("p1", "p2", "p3")] for event in events], dtype=np.float64)
    weights = np.asarray(truth["weights_is"])
    effective = np.abs(weights).sum() ** 2 / (weights**2).sum()
    print(f"hypothesis {label}: {len(weights)} weighted events, effective sample size {effective:.0f}")
    unweighted, _ = resample_iid(four_vectors, weights, n=n_events, rng=rng)
    return unweighted


def build(n_per_class: int, oversampling: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    events = np.concatenate([sample(label, n_per_class, oversampling, rng) for label in HYPOTHESES])
    label = np.repeat(np.array(list(HYPOTHESES), dtype=np.float32), n_per_class)
    order = rng.permutation(len(events))  # folds are contiguous event ranges, so the classes must be mixed
    events, label = events[order], label[order]
    densities = {
        f"logp{y}": log_p_12d(events, {**MASSES, "resonances": HYPOTHESES[y]}, gamma_nitn=15, gamma_neval=20000)
        for y in HYPOTHESES
    }
    return {"events": events.astype(np.float32), "label": label, **densities}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=250_000, help="Unweighted events per hypothesis for training")
    parser.add_argument("--n-test", type=int, default=100_000, help="Unweighted events per hypothesis for testing")
    parser.add_argument("--oversampling", type=int, default=8, help="Weighted events generated per unweighted one")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)  # the simulator draws from numpy's global generator
    rng = np.random.default_rng(args.seed)

    for split, n_events in (("train", args.n_train), ("test", args.n_test)):
        arrays = build(n_events, args.oversampling, rng)
        np.savez(args.output / f"three_body_ratio_{split}.npz", **arrays)
        log_r = arrays["logp1"] - arrays["logp0"]
        print(f"{split}: {len(log_r)} events, log r in [{log_r.min():.2f}, {log_r.max():.2f}]")

    with open(args.output / "three_body_ratio_meta.json", "w") as f:
        json.dump({"masses": MASSES, "hypotheses": HYPOTHESES, "seed": args.seed}, f, indent=2)


if __name__ == "__main__":
    main()
