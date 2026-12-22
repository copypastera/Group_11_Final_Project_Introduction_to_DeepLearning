"""Exercise training schedules and artifact boundaries without fitting any network."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from driams import baselines, training
from driams.artifacts import comparison_table, model_table
from driams.config import COUNTS, MODELS, QUICK, REFERENCE, Protocol, SITES
from driams.data import Split
from driams.evaluate import evaluate_run
from driams.pipelines.runner import PIPELINES, run_study
from driams.report import render


def stub_fit(architecture, reg, seed, train, val, protocol, **options):
    # Force the exploratory sweep to select light regularization.
    loss = .30 if reg == "light" else .40
    model = Mock(spec=architecture)
    model.state_dict.return_value = {}
    return model, [{"seed": seed, "epoch": 1}], 1, loss


def synthetic_split(n, start=0):
    return Split(np.zeros((n, 4)), np.arange(n) % 2, np.arange(start, start + n))


def synthetic_splits():
    splits = {}
    start = 0
    for key, n in COUNTS.items():
        splits[key] = synthetic_split(n, start)
        start += n
    return splits


def fake_predict(model, x, batch_size, stochastic=False):
    return np.linspace(.01, .99, len(x))


class ScheduleTests(unittest.TestCase):
    def test_full_study_keeps_models_and_baselines_separate(self):
        cfg = Protocol()
        sample = synthetic_split(2)
        splits = {name: sample for name in COUNTS}
        fake_logistic = Mock()
        fake_logistic.predict_proba.return_value = np.array([[.7, .3], [.1, .9]])
        self.assertEqual(tuple(PIPELINES), MODELS)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (patch.object(training, "fit_network", side_effect=stub_fit) as fit,
                  patch.object(baselines, "fit_logistic", return_value=fake_logistic),
                  patch.object(baselines.joblib, "dump"),
                  patch.object(training, "predict", return_value=np.array([.3, .9])) as predict,
                  patch.object(training, "set_seed") as reset, redirect_stdout(io.StringIO())):
                run_study(splits, 1.0, cfg, folder)
            self.assertEqual(fit.call_count, 12 + 3 + 3 + 15)
            self.assertEqual(reset.call_count, 15)
            self.assertEqual(reset.call_args_list[-1].args[0], 100444)
            self.assertEqual(sum(c.kwargs.get("stochastic", False) for c in predict.call_args_list),
                             5 * 3 * 50)
            selection = pd.read_csv(folder / "baselines/baseline_selection.csv")
            self.assertEqual(set(selection.selected), {"light"})
            self.assertEqual({p.name for p in (folder / "models").iterdir()}, set(MODELS))
            for name, count in zip(MODELS, (1, 50, 5)):
                dest = folder / "models" / name
                logs = pd.read_csv(dest / "training_runs.csv")
                expected = ({b + j for b in cfg.ensemble_bases for j in range(5)}
                            if name == "deep_ensemble" else set(cfg.seeds))
                self.assertEqual(set(logs.seed), expected)
                self.assertEqual(set(logs.reg), {"strong"})
                self.assertEqual(len(list((dest / "checkpoints").glob("*.pt"))), len(expected))
                self.assertTrue((dest / "training_history.csv").exists())
                self.assertEqual(len(pd.read_csv(dest / "timing.csv")), 15)
                with np.load(dest / "draws/D.npz") as f:
                    self.assertEqual(set(f.files), {"y", "row_id", *(f"{name}_{i}" for i in range(3))})
                    self.assertEqual(f[f"{name}_0"].shape, (count, 2))

    def test_complete_run_and_selective_replay(self):
        logistic = Mock()
        logistic.predict_proba.side_effect = lambda x: np.full((len(x), 2), .5)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "run.json").write_text(json.dumps({"protocol": asdict(QUICK), "model": None}))
            with (patch.object(training, "fit_network", side_effect=stub_fit),
                  patch.object(training, "predict", side_effect=fake_predict),
                  patch.object(training, "set_seed"), redirect_stdout(io.StringIO()),
                  patch.object(baselines, "fit_logistic", return_value=logistic),
                  patch.object(baselines.joblib, "dump")):
                run_study(synthetic_splits(), 1.0, QUICK, run)
            self.assertIsNone(evaluate_run(run, run))
            self.assertEqual(len(comparison_table(run, "metrics.csv")), 40)
            render(run, run, "Synthetic test", diagnostics=REFERENCE)
            self.assertTrue((run / "summary.md").is_file())
            self.assertFalse((run / "predictions.csv").exists())
            for model in MODELS:
                self.assertTrue((run / "models" / model / "summary.md").is_file())
                model_table(run, model, "delta_vs_reference.csv")
            replay = run / "replay"
            self.assertEqual(evaluate_run(run, replay, "mc_dropout"), "mc_dropout")
            self.assertEqual(list((replay / "models").iterdir()), [replay / "models/mc_dropout"])
            self.assertFalse((replay / "baselines").exists())
            pd.testing.assert_frame_equal(model_table(run, "mc_dropout", "metrics.csv"),
                                          model_table(replay, "mc_dropout", "metrics.csv"))

    def test_single_model_run_and_replay(self):
        splits = synthetic_splits()
        for name in MODELS:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                metadata = {"protocol": asdict(QUICK), "model": name}
                (run / "run.json").write_text(json.dumps(metadata))
                with (patch.object(training, "fit_network", side_effect=stub_fit) as fit,
                      patch.object(training, "predict", side_effect=fake_predict),
                      patch.object(training, "set_seed"), patch.object(baselines, "train") as baseline,
                      redirect_stdout(io.StringIO())):
                    run_study(splits, 1.0, QUICK, run, name)
                baseline.assert_not_called()
                self.assertEqual(fit.call_count, QUICK.members if name == "deep_ensemble" else 1)
                self.assertEqual(evaluate_run(run, run), name)
                replay = run / "replay"
                self.assertEqual(evaluate_run(run, replay), name)
                for root in (run, replay):
                    self.assertFalse((root / "baselines").exists())
                    self.assertEqual({p.name for p in (root / "models").iterdir()}, {name})
                    self.assertEqual((root / "models" / name / "ablation.csv").exists(),
                                     name == "deep_ensemble")
                    for csv in ("predictions.csv", "metrics.csv", "curves.csv"):
                        self.assertEqual(set(model_table(root, name, csv).site), set(SITES))
                pd.testing.assert_frame_equal(model_table(run, name, "metrics.csv"),
                                              model_table(replay, name, "metrics.csv"))
                other = next(m for m in MODELS if m != name)
                with self.assertRaisesRegex(ValueError, "contains only"):
                    evaluate_run(run, replay, other)
