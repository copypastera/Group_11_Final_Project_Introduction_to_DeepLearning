import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from driams.data import Split, scale_splits, split_ids, validate_split
from driams.metrics import acceptance, cutoffs, decompose, evaluate, risk_coverage
from driams.prepare import read_spectrum, site_labels


class DataTests(unittest.TestCase):
    def test_source_split(self):
        info = pd.DataFrame({"site": list("A" * 100 + "BCD"), "y": np.arange(103) % 2})
        ids = split_ids(info)
        self.assertEqual([len(i) for i in ids.values()], [70, 15, 15, 1, 1, 1])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), info.index)
        self.assertTrue((info.loc[ids["train"], "site"] == "A").all())
        np.testing.assert_array_equal(ids["val"], split_ids(info)["val"])

    def test_scaling_ignores_external_sites(self):
        split = Split(np.array([[3, 4]], np.float32), np.array([0]), np.array([0]))
        far = Split(split.X * 100, split.y, split.row_id)
        data, scale = scale_splits({"train": split, "test_D": far})
        self.assertAlmostEqual(scale, np.sqrt(12.5))
        np.testing.assert_allclose(data["test_D"].X, data["train"].X * 100)

    def test_reject_misordered_rows_and_corruption(self):
        x = np.ones((2, 6000), dtype=np.float32)
        x[1, 0] = 3
        rows = pd.DataFrame(dict(row_id=[4, 7], y=[0, 1],
                                 fingerprint=[hashlib.sha256(r.tobytes()).hexdigest() for r in x]))
        sample = Split(x, rows.y.to_numpy(np.int64), rows.row_id.to_numpy(np.int64))
        validate_split(sample, rows, "val")
        with self.assertRaisesRegex(ValueError, "row order"):
            validate_split(sample, rows.iloc[::-1], "val")
        x[1, 0] = 2
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_split(sample, rows, "val")

    def test_raw_label_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "id/2018").mkdir(parents=True)
            df = pd.DataFrame({"code": list("aabbcde"), "species": ["Escherichia coli"] * 6 + ["Other"],
                               "ciprofloxacin": ["S", "R", "s", "S", "I", " R ", "S"]})
            df.to_csv(folder / "id/2018/2018_clean.csv.gz", index=False)
            self.assertEqual(site_labels(folder).set_index("code").y.to_dict(), {"b": 0, "d": 1})

    def test_read_grid_and_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            data = np.column_stack([np.arange(6000), np.ones(6000)])
            np.savetxt(path, data, header="bin_index binned_intensity", comments="")
            x, kind = read_spectrum(path)
            self.assertEqual(kind, "zero_based_index")
            self.assertEqual(x.dtype, np.float32)
            data[0, 0] = 999
            np.savetxt(path, data)
            with self.assertRaisesRegex(ValueError, "bin grid"):
                read_spectrum(path)


class MetricTests(unittest.TestCase):
    def test_five_sample_example(self):
        y = np.array([0, 1, 0, 1, 1])
        draws = np.array([[.10, .20, .45, .70, .90]])
        metrics, _, risk = next(evaluate(y, draws, cutoffs(y, draws)))
        np.testing.assert_allclose(risk, [0, 0, 1 / 3, 1 / 4, 1 / 5])
        self.assertAlmostEqual(metrics["error_auroc"], .5)
        self.assertAlmostEqual(metrics["error_ap"], 1 / 3)
        self.assertAlmostEqual(metrics["excess_aurc"], risk.mean() - .04)

    def test_ties_and_no_feasible_risk(self):
        _, risk = risk_coverage([1, 0, 0], [.2, .2, .6])
        np.testing.assert_allclose(risk, [.5, .5, 1 / 3])
        y = np.array([0, 1])
        _, t = cutoffs(y, [[.75, .25]])["predictive_entropy"]
        self.assertEqual(t, -np.inf)
        m = acceptance(y, np.ones(2), np.ones(2), t)
        self.assertEqual(m["coverage"], 0)
        self.assertTrue(np.isnan(m["risk"]))

    def test_draws_and_variance(self):
        p, scores = decompose([[.25, .5], [.75, .5]])
        np.testing.assert_allclose(p, .5)
        np.testing.assert_allclose(scores["predictive_variance"], [.0625, 0])
        self.assertGreater(scores["mutual_information"][0], 0)
        self.assertEqual(scores["mutual_information"][1], 0)
        with self.assertRaises(ValueError):
            decompose([[np.nan]])

    def test_frozen_threshold_and_fnr_denominator(self):
        y = np.array([0, 1, 1, 1])
        frozen = cutoffs(y, [[.01, .95, .95, .98]])
        row, _, _ = next(evaluate(y, np.array([[.01, .01, .99, .48]]), frozen))
        self.assertEqual(row["accepted_r"], 2)
        self.assertEqual(row["accepted_fnr"], .5)
        self.assertAlmostEqual(row["risk"], 1 / 3)
        self.assertEqual(row["coverage"], .75)
