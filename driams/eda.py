"""Descriptive diagnostics kept separate from model selection."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SITES, TASK


def describe(splits, out):
    rows = []
    for name, split in splits.items():
        rows.append(dict(split=name, n=len(split.y), resistant=int(split.y.sum()),
                         prevalence=split.y.mean(), zero_fraction=(split.X == 0).mean()))
    pd.DataFrame(rows).to_csv(out / "cohort.csv", index=False)

    # Restrict A to training data. Match sample counts for every site and class.
    data = [splits["train"], *(splits[f"test_{s}"] for s in SITES[1:])]
    x = np.concatenate([split.X for split in data])
    y = np.concatenate([split.y for split in data])
    site = np.concatenate([np.repeat(s, len(d.y)) for s, d in zip(SITES, data)])
    groups = {(s, k): np.flatnonzero((site == s) & (y == k)) for s in SITES for k in [0, 1]}
    size = min(300, min(map(len, groups.values())))
    rng = np.random.default_rng(TASK["seed"])
    distances = []
    for repeat in range(30):
        sample = {k: rng.choice(ids, size, replace=False) for k, ids in groups.items()}
        if repeat == 0:
            domain_ids = np.sort(np.concatenate(list(sample.values())))
        means = {k: x[ids].mean(axis=0, dtype=np.float64) for k, ids in sample.items()}
        for s in SITES:
            distances.append((repeat, f"{s} S vs R", np.linalg.norm(means[s, 0] - means[s, 1])))
            if s != "A":
                for k, label in enumerate("SR"):
                    dist = np.linalg.norm(means["A", k] - means[s, k])
                    distances.append((repeat, f"A vs {s} {label}", dist))
    pd.DataFrame(distances, columns=["repeat", "comparison", "distance"]).to_csv(
        out / "distances.csv", index=False)
    labels = site[domain_ids]
    strata = [f"{s}_{k}" for s, k in zip(labels, y[domain_ids])]
    folds = StratifiedKFold(5, shuffle=True, random_state=TASK["seed"]).split(labels, strata)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    predicted = cross_val_predict(classifier, x[domain_ids], labels, cv=folds)
    matrix = confusion_matrix(labels, predicted, labels=SITES)
    pd.DataFrame(matrix, index=SITES, columns=SITES).to_csv(out / "site_confusion.csv")
    print(f"Site diagnostic (5-fold accuracy): {np.mean(predicted == labels):.4f}", flush=True)
