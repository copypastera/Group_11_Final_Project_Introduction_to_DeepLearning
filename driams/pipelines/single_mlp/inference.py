"""One deterministic sigmoid probability per spectrum, with dropout disabled."""

from ... import training


def predict(model, x, cfg, offset):
    return training.predict(model, x, cfg.single_eval_batch_size)[None, :]
