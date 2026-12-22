"""CPU training and inference for all three uncertainty methods and baselines."""

import random
import warnings
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import C_GRID, REGULARIZATION, SITES, TASK


class MLP(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(TASK["n_bins"], 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def predict(model, x, batch_size, stochastic=False):
    model.eval()
    if stochastic:
        for layer in model.modules():
            if isinstance(layer, nn.Dropout):
                layer.train()
    batches = DataLoader(torch.from_numpy(x), batch_size=batch_size, shuffle=False)
    p = torch.cat([model(batch).sigmoid() for batch in batches])
    model.eval()
    return p.numpy().astype(np.float64)


def fit_network(architecture, reg, seed, train, val, cfg, arm):
    set_seed(seed)
    dropout, decay = REGULARIZATION[reg]
    model = architecture(dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=decay)
    criterion = nn.BCEWithLogitsLoss()
    dataset = TensorDataset(torch.from_numpy(train.X), torch.from_numpy(train.y).float())
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    best_loss = patience_loss = np.inf
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss, seed {seed}")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        eval_batch = cfg.single_eval_batch_size if arm == "single_mlp" else cfg.batch_size
        p = predict(model, val.X, eval_batch)
        if arm == "mc_dropout":
            p = np.clip(p, 1e-12, 1 - 1e-12)
        nll = log_loss(val.y, p, labels=[0, 1])
        history.append(dict(arm=arm, model=architecture.__name__, reg=reg, seed=seed, epoch=epoch,
                            train_nll=total / len(train.y), val_nll=nll))
        # Keep the true minimum, even when an improvement is too small to reset patience.
        if nll < best_loss:
            best_loss, best_epoch = nll, epoch
            best_state = {key: v.detach().clone() for key, v in model.state_dict().items()}
        if nll < patience_loss - cfg.min_delta:
            patience_loss, stale = nll, 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, best_loss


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


def train_models(train, val, rms, cfg, out):
    checkpoints = out / "checkpoints"
    checkpoints.mkdir()
    logistic = fit_logistic(train, val, out)
    joblib.dump({"model": logistic, "scale": rms}, checkpoints / "logistic.joblib")
    models, history, trials = {}, [], []

    def fit(architecture, reg, seed, arm):
        name = architecture.__name__
        started = perf_counter()
        model, rows, epoch, nll = fit_network(architecture, reg, seed, train, val, cfg, arm)
        models[arm, name, reg, seed] = model
        history.extend(rows)
        trials.append(dict(arm=arm, model=name, reg=reg, seed=seed, best_epoch=epoch,
                           val_nll=nll, seconds=perf_counter() - started))
        torch.save(dict(state_dict=model.state_dict(), model=name, seed=seed, scale=rms,
                        dropout=REGULARIZATION[reg][0], epoch=epoch, val_nll=nll),
                   checkpoints / f"{arm}_{name}_{reg}_{seed}.pt")
        print(f"  {arm} {name} {reg} seed {seed}  best epoch {epoch:2d}  val NLL {nll:.5f}", flush=True)

    for architecture in [MLP, CNN1D]:
        for reg in REGULARIZATION:
            for seed in cfg.seeds:
                fit(architecture, reg, seed, "baseline")
    grid = pd.DataFrame(trials).groupby(["model", "reg"]).val_nll.mean().unstack()
    selected = grid.idxmin(axis=1).to_dict()
    grid.assign(selected=grid.idxmin(axis=1)).to_csv(out / "baseline_selection.csv")

    # The main study uses the frozen strong MLP, independent of the exploratory grid.
    # Preserve separate training jobs even where different methods use the same seeds.
    for arm in ("single_mlp", "mc_dropout"):
        for seed in cfg.seeds:
            fit(MLP, "strong", seed, arm)
    for base in cfg.ensemble_bases:
        for seed in range(base, base + cfg.members):
            fit(MLP, "strong", seed, "deep_ensemble")
    pd.DataFrame(trials).to_csv(out / "training_runs.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    return logistic, models, selected


def infer(trained, splits, cfg, out):
    logistic, models, selected = trained
    draws = out / "draws"
    draws.mkdir()
    timing = []
    for offset, site in enumerate(("val", *SITES)):
        split = splits["val" if site == "val" else f"test_{site}"]
        x = split.X
        arrays = {"row_id": split.row_id, "y": split.y,
                  "logistic_regression": logistic.predict_proba(x)[:, 1][None, :]}
        for run, seed in enumerate(cfg.seeds):
            model = models["single_mlp", "MLP", "strong", seed]
            start = perf_counter()
            arrays[f"single_mlp_{run}"] = predict(model, x, cfg.single_eval_batch_size)[None, :]
            single_time = perf_counter() - start
            for name, reg in selected.items():
                p = predict(models["baseline", name, reg, seed], x, cfg.batch_size)
                arrays[f"baseline_{name}_{run}"] = p[None, :]
            model = models["mc_dropout", "MLP", "strong", seed]
            set_seed(100000 + seed * 10 + offset)
            start = perf_counter()
            arrays[f"mc_dropout_{run}"] = np.stack([
                predict(model, x, cfg.batch_size, stochastic=True) for _ in range(cfg.passes)
            ])
            mc_time = perf_counter() - start
            base = cfg.ensemble_bases[run]
            start = perf_counter()
            arrays[f"deep_ensemble_{run}"] = np.stack([
                predict(models["deep_ensemble", "MLP", "strong", s], x, cfg.batch_size)
                for s in range(base, base + cfg.members)
            ])
            timing.append(dict(site=site, run=run, single_s=single_time, mc_s=mc_time,
                               ensemble_s=perf_counter() - start))
        np.savez_compressed(draws / f"{site}.npz", **arrays)
        print(f"  Saved draws for {site} ({len(x):,} rows)", flush=True)
    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)
