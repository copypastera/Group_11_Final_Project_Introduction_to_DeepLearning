"""Score each model in isolation, with validation cutoffs frozen across sites."""

import json

import numpy as np
import pandas as pd

from .config import COUNTS, MODELS, SITES
from .metrics import cutoffs, decompose, evaluate


def experiments(cfg, model=None):
    """Yield method, run number, archive key and expected draw count."""
    if model in (None, "baselines"):
        yield "logistic_regression", 0, "logistic_regression", 1
        for i in range(len(cfg["seeds"])):
            for name in ("baseline_MLP", "baseline_CNN1D"):
                yield name, i, f"{name}_{i}", 1
    for name in MODELS:
        if model is not None and model != name:
            continue
        count = {"mc_dropout": cfg["passes"], "deep_ensemble": cfg["members"]}.get(name, 1)
        seeds = cfg["ensemble_bases"] if name == "deep_ensemble" else cfg["seeds"]
        for i in range(len(seeds)):
            yield name, i, f"{name}_{i}", count


def load_draws(folder, site, expected):
    with np.load(folder / f"{site}.npz", allow_pickle=False) as f:
        arrays = {key: f[key] for key in ("row_id", "y", *(k for _, _, k, _ in expected))}
    count = COUNTS["val" if site == "val" else f"test_{site}"]
    if (arrays["y"].shape != (count,) or arrays["row_id"].shape != (count,)
            or len(np.unique(arrays["row_id"])) != count):
        raise ValueError(f"Invalid {site} label or row count")
    for _, _, key, n in expected:
        if arrays[key].shape != (n, count):
            raise ValueError(f"Inconsistent draws for {site}/{key}")
    return arrays


def score_folder(draws_dir, out, cfg, model):
    expected = list(experiments(cfg, model))
    val = load_draws(draws_dir, "val", expected)
    thresholds = {key: cutoffs(val["y"], val[key]) for _, _, key, _ in expected}
    seen = set(val["row_id"])
    rows, curves, baselines, ablation, predictions = [], [], [], [], []
    for site in SITES:
        data = load_draws(draws_dir, site, expected)
        if seen.intersection(data["row_id"]):
            raise ValueError(f"Overlapping row IDs at site {site}")
        seen.update(data["row_id"])
        y = data["y"]
        for method, i, key, n in expected:
            draws = data[key]
            ids = dict(method=method, run=i, site=site)
            p, scores = decompose(draws)
            predictions.append(pd.DataFrame(dict(**ids, row_id=data["row_id"], y=y, p=p, **scores)))
            for row, coverage, risk in evaluate(y, draws, thresholds[key]):
                if model == "baselines":
                    baselines.append(dict(**ids, **row))
                    if method != "logistic_regression":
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
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    if ablation:
        pd.DataFrame(ablation).to_csv(out / "ablation.csv", index=False)
    if baselines:
        table = pd.DataFrame(baselines)
        table.to_csv(out / "sweep_per_run.csv", index=False)
        table.groupby(["method", "site"])[["auroc", "nll", "error_auroc", "aurc"]].mean().to_csv(
            out / "sweep.csv")


def evaluate_run(run, out, model=None):
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    saved = metadata.get("model")
    if saved is not None and (saved not in MODELS or model not in (None, saved)):
        raise ValueError(f"Run contains only {saved}")
    selected = model or saved
    if selected is not None and selected not in MODELS:
        raise ValueError(f"Unknown model: {selected}")
    for name in (["baselines", *MODELS] if selected is None else [selected]):
        relative = "baselines" if name == "baselines" else f"models/{name}"
        # Older runs stored all methods in one draws directory.
        source = run / "draws" if (run / "draws").is_dir() else run / relative / "draws"
        score_folder(source, out / relative, metadata["protocol"], name)
    return selected
