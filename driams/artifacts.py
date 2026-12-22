"""Paths and table boundaries shared by training, replay, audit and reporting."""

import pandas as pd

from .config import MODELS


def model_table(source, method, filename):
    folder = source / "baselines" if method == "logistic_regression" else source / "models" / method
    path = folder / filename
    rows = pd.read_csv(path)
    if set(rows.method) != {method}:
        raise ValueError(f"Expected only {method} in {path}")
    return rows


def comparison_table(source, filename):
    return pd.concat([model_table(source, name, filename)
                      for name in ("logistic_regression", *MODELS)], ignore_index=True)
