"""Every training of a run gets its own reproducible seed."""

from needle.tasks.base.training import training_seed


def test_seed_is_stable_and_distinct_per_training() -> None:
    assert training_seed("model_A", "nominal", 0, 0) == training_seed("model_A", "nominal", 0, 0)
    seeds = {
        training_seed(estimator, systematic, ensemble, fold)
        for estimator in ("model_A", "model_B")
        for systematic in ("nominal", "up")
        for ensemble in range(100)
        for fold in range(10)
    }
    assert len(seeds) == 2 * 2 * 100 * 10
    assert all(0 <= seed < 2**32 for seed in seeds)
