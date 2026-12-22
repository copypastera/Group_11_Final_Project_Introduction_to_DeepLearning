"""Fit one pipeline at a time and persist its checkpoints and probability draws."""

from time import perf_counter

import numpy as np
import pandas as pd

from .. import baselines
from ..config import SITES
from ..training import Trainer
from . import deep_ensemble, mc_dropout, single_mlp

PIPELINES = {
    "single_mlp": single_mlp,
    "mc_dropout": mc_dropout,
    "deep_ensemble": deep_ensemble,
}


def run_pipeline(pipeline, splits, rms, cfg, folder):
    """Finish one method and release its networks before fitting the next."""
    trainer = Trainer(splits["train"], splits["val"], rms, cfg, folder)
    models = pipeline.train(trainer)
    trainer.save_logs()
    draws = folder / "draws"
    draws.mkdir()
    timing = []
    for offset, site in enumerate(("val", *SITES)):
        split = splits["val" if site == "val" else f"test_{site}"]
        arrays = {"row_id": split.row_id, "y": split.y}
        for key, model in models.items():
            start = perf_counter()
            arrays[key] = pipeline.predict(model, split.X, cfg, offset)
            timing.append(dict(site=site, predictor=key, seconds=perf_counter() - start))
        np.savez_compressed(draws / f"{site}.npz", **arrays)
    pd.DataFrame(timing).to_csv(folder / "timing.csv", index=False)


def run_study(splits, rms, cfg, out, model=None):
    if model is None:
        run_pipeline(baselines, splits, rms, cfg, out / "baselines")
    for name in (PIPELINES if model is None else [model]):
        run_pipeline(PIPELINES[name], splits, rms, cfg, out / "models" / name)
