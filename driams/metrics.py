"""Metrics for a single independent run. Higher uncertainty ranks errors first."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss, roc_auc_score


def entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def decompose(draws):
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 2 or not draws.size or not ((draws >= 0) & (draws <= 1)).all():
        raise ValueError("Expected a nonempty draws × samples matrix of probabilities")
    p = draws.mean(axis=0)
    scores = {"predictive_entropy": entropy(p)}
    if len(draws) > 1:
        expected = entropy(draws).mean(axis=0)
        scores.update(expected_entropy=expected,
                      mutual_information=np.maximum(0, scores["predictive_entropy"] - expected),
                      predictive_variance=draws.var(axis=0))
    return p, scores


def risk_coverage(errors, scores):
    """Expected cumulative risk over all orders inside each tied block."""
    errors, scores = np.asarray(errors, float), np.asarray(scores, float)
    if not len(errors) or errors.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected matching, non-empty errors and finite scores")
    order = np.argsort(scores, kind="stable")
    _, starts, counts = np.unique(scores[order], return_index=True, return_counts=True)
    block_means = np.add.reduceat(errors[order], starts) / counts
    k = np.arange(1, len(order) + 1)
    return k / len(order), np.cumsum(np.repeat(block_means, counts)) / k


def cutoffs(val_y, val_draws):
    p, scores = decompose(val_draws)
    errors = (p >= 0.5) != val_y
    thresholds = {}
    for name, score in scores.items():
        # At deployment every row tied at the cutoff must receive the same decision.
        order = np.argsort(score)
        unique, counts = np.unique(score, return_counts=True)
        n = counts.cumsum()
        feasible = unique[np.cumsum(errors[order])[n - 1] / n <= 0.10]
        thresholds[name] = (np.quantile(score, 0.80, method="higher"),
                            feasible[-1] if feasible.size else -np.inf)
    return thresholds


def acceptance(y, errors, scores, tau):
    keep = scores <= tau
    positive = keep & (y == 1)
    return dict(tau=tau, coverage=keep.mean(), risk=errors[keep].mean() if keep.any() else np.nan,
                accepted_fnr=errors[positive].mean() if positive.any() else np.nan,
                accepted_n=int(keep.sum()), accepted_r=int(positive.sum()),
                accepted_fn=int(errors[positive].sum()))


def classification(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return dict(n=len(y), auroc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                fnr=fn / (fn + tp), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                accuracy=(tn + tp) / len(y), balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                f1_r=2 * tp / (2 * tp + fp + fn),
                tn=tn, fp=fp, fn=fn, tp=tp, nll=log_loss(y, p, labels=[0, 1]),
                brier=np.mean((p - y) ** 2))


def evaluate(y, draws, thresholds):
    """Yield one row and its full curve for each score, never pooling runs."""
    p, scores = decompose(draws)
    if y.shape != p.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned binary labels with both classes")
    cls = classification(y, p)
    errors = (p >= 0.5) != y
    rankable = np.unique(errors).size == 2
    oracle = np.mean(np.cumsum(np.sort(errors)) / np.arange(1, len(y) + 1))
    for name, score in scores.items():
        coverage, risk = risk_coverage(errors, score)
        cov80, risk10 = thresholds[name]
        row = dict(score=name, **cls, mean_score=score.mean(), error_rate=errors.mean(),
                   error_auroc=roc_auc_score(errors, score) if rankable else np.nan,
                   error_ap=average_precision_score(errors, score) if rankable else np.nan,
                   aurc=risk.mean(), excess_aurc=risk.mean() - oracle,
                   **acceptance(y, errors, score, cov80))
        secondary = acceptance(y, errors, score, risk10)
        row.update({f"risk10_{k}": v for k, v in secondary.items()})
        yield row, coverage, risk
