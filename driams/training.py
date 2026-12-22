"""Shared neural network fitting, early stopping and checkpoint storage."""

import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import REGULARIZATION, TASK


class MLP(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(TASK["n_bins"], 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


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


def fit_network(architecture, reg, seed, train, val, cfg, *, eval_batch=None, clip=None):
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
        p = predict(model, val.X, eval_batch or cfg.batch_size)
        if clip is not None:
            p = np.clip(p, clip, 1 - clip)
        nll = log_loss(val.y, p, labels=[0, 1])
        history.append(dict(model=architecture.__name__, reg=reg, seed=seed, epoch=epoch,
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


class Trainer:
    """Own one pipeline's training inputs, logs and checkpoints."""

    def __init__(self, train, val, rms, cfg, out):
        self.train = train
        self.val = val
        self.rms = rms
        self.cfg = cfg
        self.out = out
        self.trials = []
        self.history = []
        self.checkpoints = out / "checkpoints"
        self.checkpoints.mkdir(parents=True)

    def fit(self, seed, architecture=MLP, reg="strong", *, eval_batch=None, clip=None):
        name = architecture.__name__
        started = perf_counter()
        model, rows, epoch, nll = fit_network(
            architecture, reg, seed, self.train, self.val, self.cfg, eval_batch=eval_batch, clip=clip
        )
        self.history.extend(rows)
        self.trials.append(dict(model=name, reg=reg, seed=seed, best_epoch=epoch,
                                val_nll=nll, seconds=perf_counter() - started))
        torch.save(dict(state_dict=model.state_dict(), model=name, seed=seed, scale=self.rms,
                        dropout=REGULARIZATION[reg][0], epoch=epoch, val_nll=nll),
                   self.checkpoints / f"{name}_{reg}_{seed}.pt")
        print(f"  {self.out.name} {name} {reg} seed {seed}  best epoch {epoch:2d}  val NLL {nll:.5f}",
              flush=True)
        return model

    def save_logs(self):
        pd.DataFrame(self.trials).to_csv(self.out / "training_runs.csv", index=False)
        pd.DataFrame(self.history).to_csv(self.out / "training_history.csv", index=False)
