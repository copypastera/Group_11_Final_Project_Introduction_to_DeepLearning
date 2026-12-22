"""Repeated stochastic passes with an independent random stream per seed and site."""

import numpy as np

from ... import training


def predict(fitted, x, cfg, offset):
    seed, model = fitted
    # The original study assigns offsets 0..4 to validation and test sites A..D.
    training.set_seed(100000 + seed * 10 + offset)
    return np.stack([
        training.predict(model, x, cfg.batch_size, stochastic=True)
        for _ in range(cfg.passes)
    ])
