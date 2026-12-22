"""Fit independent MLPs with the submitted MC validation loss settings."""


def train(trainer):
    return {
        f"mc_dropout_{i}": (seed, trainer.fit(seed, clip=1e-12))
        for i, seed in enumerate(trainer.cfg.seeds)
    }
