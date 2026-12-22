"""Optional audit of the three original submissions using their saved probabilities."""

import numpy as np
import pandas as pd

from .config import REFERENCE, SITES
from .artifacts import comparison_table
from .metrics import cutoffs, evaluate


def archived_draws(folder, splits):
    """Align each archive with the canonical rows before computing any metric."""
    def aligned(name, ids, y, probabilities):
        split = splits["val" if name == "val" else f"test_{name}"]
        if not np.array_equal(ids, split.row_id) or not np.array_equal(y, split.y):
            raise ValueError(f"Archive rows differ from prepared data at {name}")
        return np.asarray(probabilities)

    single = folder / "single_mlp"
    val = pd.read_csv(single / "predictions_source_val.csv", float_precision="round_trip")
    val["site"] = "val"
    test = pd.read_csv(single / "predictions.csv", float_precision="round_trip")
    frames = pd.concat([val, test])
    for (method, run), group in frames.groupby(["method", "run_id"]):
        yield method, run, {
            site: aligned(site, df.row_id, df.y_true, df.p_resistant.to_numpy()[None, :])
            for site, df in group.groupby("site")
        }

    with np.load(folder / "mc_dropout/mc_dropout_t_pass_probs.npz", allow_pickle=False) as f:
        mc = dict(f)
    for run, seed in enumerate((42, 43, 44)):
        draws = {}
        for site in ("val", *SITES):
            idx = (mc["run_seed"] == seed) & (mc["site"] == site)
            draws[site] = aligned(site, mc["row_id"][idx], mc["y_true"][idx], mc["probs"][idx].T)
        yield "mc_dropout", run, draws

    for run in range(3):
        draws = {}
        for site in ("val", *SITES):
            path = folder / "deep_ensemble/member_probabilities" / f"run{run}_{site}.npz"
            with np.load(path, allow_pickle=False) as f:
                draws[site] = aligned(site, f["row_id"], f["y_true"], f["probabilities"])
        yield "deep_ensemble", run, draws


def audit(folder, splits):
    results, ablations = [], []
    for method, run, draws in archived_draws(folder, splits):
        for count in ([1, 3, 5] if method == "deep_ensemble" else [len(draws["val"])]):
            thresholds = cutoffs(splits["val"].y, draws["val"][:count])
            for site in SITES:
                y = splits[f"test_{site}"].y
                for row, _, _ in evaluate(y, draws[site][:count], thresholds):
                    record = dict(method=method, run=run, site=site, **row)
                    if count == len(draws["val"]):
                        results.append(record)
                    if method == "deep_ensemble" and row["score"] == "predictive_entropy":
                        ablations.append(dict(**record, members=count))
    keys = ["method", "run", "site", "score"]
    metrics = comparison_table(REFERENCE, "metrics.csv")
    ablation = pd.read_csv(REFERENCE / "models/deep_ensemble/ablation.csv")
    for file, table, records, index in [("metrics", metrics, results, keys),
                                        ("ablation", ablation, ablations, keys + ["members"])]:
        expected = table.set_index(index).sort_index()
        actual = pd.DataFrame(records).set_index(index).sort_index()[expected.columns]
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-9, rtol=0)
        print(f"{file}: verified {len(actual)} rows x {len(actual.columns)} numeric fields")
