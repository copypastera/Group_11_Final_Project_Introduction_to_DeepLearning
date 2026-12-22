"""Exercise the real study schedule with stub fits and synthetic probabilities."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from driams import training
from driams.config import Protocol, SITES
from driams.data import Split


class ScheduleTests(unittest.TestCase):
    def test_selection_and_frozen_study_are_separate(self):
        cfg = Protocol()
        sample = Split(np.zeros((2, 4)), np.array([0, 1]), np.array([1, 2]))
        fake_logistic = Mock()
        fake_logistic.predict_proba.return_value = np.array([[.7, .3], [.1, .9]])

        def stub_fit(architecture, reg, seed, train, val, protocol, arm):
            # Force a light baseline to win and ensure the study still uses strong MLPs.
            loss = .30 if reg == "light" else .40
            return Mock(), [{"arm": arm}], 1, loss

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (patch.object(training, "fit_network", side_effect=stub_fit) as fit,
                  patch.object(training, "fit_logistic", return_value=fake_logistic),
                  patch.object(training.joblib, "dump"),
                  patch.object(training.torch, "save")):
                trained = training.train_models(sample, sample, 1.0, cfg, folder)
            _, models, selected = trained
            self.assertEqual(fit.call_count, 12 + 3 + 3 + 15)
            self.assertEqual(selected, {"CNN1D": "light", "MLP": "light"})
            self.assertIn(("single_mlp", "MLP", "strong", 42), models)
            seeds = {key[-1] for key in models if key[0] == "deep_ensemble"}
            self.assertEqual(seeds, {base + j for base in (42, 52, 62) for j in range(5)})

            splits = {f"test_{s}": sample for s in SITES}
            with (patch.object(training, "predict", return_value=np.array([.3, .9])),
                  patch.object(training, "set_seed") as reset):
                training.infer(trained, dict(val=sample, **splits), cfg, folder)
            self.assertEqual(len(reset.call_args_list), 15)
            self.assertEqual(reset.call_args_list[-1].args[0], 100444)
            with np.load(folder / "draws/D.npz") as f:
                self.assertEqual(f["deep_ensemble_2"].shape, (5, 2))
                self.assertEqual(f["mc_dropout_1"].shape, (50, 2))
                self.assertEqual(f["single_mlp_0"].shape, (1, 2))
