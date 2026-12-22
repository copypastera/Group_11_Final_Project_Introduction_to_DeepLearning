import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from driams.artifacts import comparison_table, model_table
from driams.config import COUNTS, MODELS, QUICK, REFERENCE, SITES
from driams.evaluate import evaluate_run, experiments
from driams.report import render, summarize


class ReportTests(unittest.TestCase):
    def test_snapshot(self):
        rows = comparison_table(REFERENCE, "metrics.csv")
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
        rows = comparison_table(REFERENCE, "metrics.csv").query("score == 'predictive_entropy'")
        curves = comparison_table(REFERENCE, "curves.csv")
        area = curves.groupby(["method", "site"]).risk.mean()
        np.testing.assert_allclose(area, rows.groupby(["method", "site"]).aurc.mean(), atol=1e-9)
        five = model_table(REFERENCE, "deep_ensemble", "ablation.csv").query("members == 5")
        keys = ["run", "site"]
        ensemble = rows.query("method == 'deep_ensemble'").set_index(keys).sort_index()
        pd.testing.assert_frame_equal(ensemble, five.drop(columns="members").set_index(keys).sort_index())

    def test_legacy_replay_splits_combined_draws(self):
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
            means, _, counts = summarize(comparison_table(folder, "metrics.csv"))
            self.assertEqual(len(means), 40)
            self.assertEqual(counts.max(), 1)
            self.assertEqual(len(model_table(folder, "deep_ensemble", "ablation.csv")), 8)
            self.assertFalse((folder / "metrics.csv").exists())
            for model in MODELS:
                model_table(folder, model, "predictions.csv")
                model_table(folder, model, "curves.csv")

    def test_model_report_is_self_contained(self):
        for model in MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                report = render(REFERENCE, out, "Submitted results", model=model)
                self.assertEqual(report, out / "models" / model / "summary.md")
                self.assertEqual(list((out / "models").iterdir()), [report.parent])
                self.assertTrue((report.parent / "figures/risk_coverage.png").is_file())
                model_table(out, model, "summary.csv")

    def test_misfiled_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "models/mc_dropout"
            folder.mkdir(parents=True)
            (folder / "metrics.csv").write_text("method\nsingle_mlp\n")
            with self.assertRaisesRegex(ValueError, "Expected only mc_dropout"):
                model_table(Path(tmp), "mc_dropout", "metrics.csv")
