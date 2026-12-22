import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from driams.config import COUNTS, QUICK, REFERENCE, SITES
from driams.evaluate import evaluate_run, experiments
from driams.report import summarize


class ReportTests(unittest.TestCase):
    def test_snapshot(self):
        rows = pd.read_csv(REFERENCE / "metrics.csv")
        means, _, counts = summarize(rows)
        self.assertEqual(len(rows), 112)
        self.assertEqual(len(means), 40)
        self.assertEqual(counts.sum(), 112)
        self.assertAlmostEqual(means.loc[("deep_ensemble", "D", "predictive_entropy"), "auroc"], .6743, 4)
        changed = rows.copy()
        changed.loc[0, "tau"] += .01
        with self.assertRaisesRegex(ValueError, "cutoff"):
            summarize(changed)

    def test_archived_curves_and_ablation(self):
        rows = pd.read_csv(REFERENCE / "metrics.csv").query("score == 'predictive_entropy'")
        curves = pd.read_csv(REFERENCE / "curves.csv")
        area = curves.groupby(["method", "site"]).risk.mean()
        np.testing.assert_allclose(area, rows.groupby(["method", "site"]).aurc.mean(), atol=1e-9)
        five = pd.read_csv(REFERENCE / "ablation.csv").query("members == 5")
        keys = ["run", "site"]
        ensemble = rows.query("method == 'deep_ensemble'").set_index(keys).sort_index()
        pd.testing.assert_frame_equal(ensemble, five.drop(columns="members").set_index(keys).sort_index())

    def test_replay_with_synthetic_draws(self):
        cfg = asdict(QUICK)
        rng = np.random.default_rng(10)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.json").write_text(json.dumps({"protocol": cfg}))
            (folder / "draws").mkdir()
            start = 0
            for site in ("val", *SITES):
                n = COUNTS["val" if site == "val" else f"test_{site}"]
                arrays = {k: rng.random((m, n)) for _, _, k, m in experiments(cfg)}
                np.savez(folder / f"draws/{site}.npz", row_id=np.arange(start, start + n),
                         y=np.arange(n) % 2, **arrays)
                start += n
            evaluate_run(folder, folder)
            means, _, counts = summarize(pd.read_csv(folder / "metrics.csv"))
            self.assertEqual(len(means), 40)
            self.assertEqual(counts.max(), 1)
            self.assertEqual(len(pd.read_csv(folder / "ablation.csv")), 8)
