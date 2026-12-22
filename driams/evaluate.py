"""Convert saved validation and test probabilities into comparable tables."""

import json

import numpy as np
import pandas as pd

from .config import COUNTS, SITES
from .metrics import cutoffs, decompose, evaluate


def experiments(cfg):
    yield "logistic_regression", 0, "logistic_regression", 1
    for i in range(len(cfg["seeds"])):
        for method in ("baseline_MLP", "baseline_CNN1D", "single_mlp", "mc_dropout", "deep_ensemble"):
            n = {"mc_dropout": cfg["passes"], "deep_ensemble": cfg["members"]}.get(method, 1)
            yield method, i, f"{method}_{i}", n


def load_draws(folder, site, cfg):
    with np.load(folder / f"{site}.npz", allow_pickle=False) as f:
        arrays = dict(f)
    count = COUNTS["val" if site == "val" else f"test_{site}"]
    if arrays["y"].shape != (count,) or len(np.unique(arrays["row_id"])) != count:
        raise ValueError(f"Invalid {site} label or row count")
    for _, _, key, n in experiments(cfg):
        if arrays[key].shape != (n, count):
            raise ValueError(f"Inconsistent draws for {site}/{key}")
    return arrays


def evaluate_run(run, out):
    cfg = json.loads((run / "run.json").read_text())["protocol"]
    val = load_draws(run / "draws", "val", cfg)
    seen = set(val["row_id"])
    rows, curves, baselines, ablation, predictions = [], [], [], [], []
    for site in SITES:
        data = load_draws(run / "draws", site, cfg)
        if seen.intersection(data["row_id"]):
            raise ValueError(f"Overlapping row IDs at site {site}")
        seen.update(data["row_id"])
        y = data["y"]
        for method, i, key, n in experiments(cfg):
            draws = data[key]
            ids = dict(method=method, run=i, site=site)
            p, scores = decompose(draws)
            predictions.append(pd.DataFrame(dict(**ids, row_id=data["row_id"], y=y, p=p, **scores)))
            thresholds = cutoffs(val["y"], val[key])
            for row, coverage, risk in evaluate(y, draws, thresholds):
                if method.startswith("baseline_") or method == "logistic_regression":
                    baselines.append(dict(**ids, **row))
                if method.startswith("baseline_"):
                    continue
                rows.append(dict(**ids, **row))
                if row["score"] == "predictive_entropy":
                    curves.append(pd.DataFrame(dict(**ids, coverage=coverage, risk=risk)))
            if method == "deep_ensemble":
                for size in sorted({1, min(n, 3), n}):
                    limits = cutoffs(val["y"], val[key][:size])
                    row, _, _ = next(evaluate(y, draws[:size], limits))
                    ablation.append(dict(**ids, members=size, **row))

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(ablation).to_csv(out / "ablation.csv", index=False)
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    table = pd.DataFrame(baselines)
    table.to_csv(out / "baselines_per_run.csv", index=False)
    table.groupby(["method", "site"])[["auroc", "nll", "error_auroc", "aurc"]].mean().to_csv(
        out / "baselines.csv")
