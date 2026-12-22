"""Keep per-member probabilities in seed order for aggregation and size ablation."""

import numpy as np

from ... import training


def predict(members, x, cfg, offset):
    return np.stack([training.predict(model, x, cfg.batch_size) for model in members])
