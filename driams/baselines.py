"""Exploratory baseline selection, separate from the three fixed uncertainty pipelines."""

import warnings

import joblib
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from torch import nn

from . import training
from .config import C_GRID, REGULARIZATION


class CNN1D(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=2, padding=4), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(32),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64 * 32, 1))

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1))).squeeze(-1)


def fit_logistic(train, val, out):
    trials, candidates = [], {}
    for c in C_GRID:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=5000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train.X, train.y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        nll = log_loss(val.y, model.predict_proba(val.X)[:, 1])
        trials.append(dict(C=c, converged=converged, val_nll=nll))
        if converged:
            candidates[c] = (nll, model)
    pd.DataFrame(trials).to_csv(out / "logistic_trials.csv", index=False)
    if not candidates:
        raise RuntimeError("No logistic regression trial converged")
    return min(candidates.values(), key=lambda trial: trial[0])[1]


def train(trainer):
    logistic = fit_logistic(trainer.train, trainer.val, trainer.out)
    joblib.dump({"model": logistic, "scale": trainer.rms}, trainer.checkpoints / "logistic.joblib")
    candidates = {}
    for architecture in (training.MLP, CNN1D):
        for reg in REGULARIZATION:
            for seed in trainer.cfg.seeds:
                candidates[architecture.__name__, reg, seed] = trainer.fit(seed, architecture, reg)
    grid = pd.DataFrame(trainer.trials).groupby(["model", "reg"]).val_nll.mean().unstack()
    selected = grid.idxmin(axis=1)
    grid.assign(selected=selected).to_csv(trainer.out / "baseline_selection.csv")
    models = {"logistic_regression": logistic}
    for name, reg in selected.items():
        for i, seed in enumerate(trainer.cfg.seeds):
            models[f"baseline_{name}_{i}"] = candidates[name, reg, seed]
    return models


def predict(model, x, cfg, offset):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1][None, :]
    return training.predict(model, x, cfg.batch_size)[None, :]
