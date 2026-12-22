"""Fit the single-network reference independently for each study seed."""


def train(trainer):
    return {
        f"single_mlp_{i}": trainer.fit(seed, eval_batch=trainer.cfg.single_eval_batch_size)
        for i, seed in enumerate(trainer.cfg.seeds)
    }
