"""Train a fresh group of networks for each independent ensemble run."""


def train(trainer):
    ensembles = {}
    for i, base in enumerate(trainer.cfg.ensemble_bases):
        seeds = range(base, base + trainer.cfg.members)
        ensembles[f"deep_ensemble_{i}"] = [trainer.fit(seed) for seed in seeds]
    return ensembles
