"""Independent checks on the book's measurements. No model or network required."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class CheckPublishedExperiment(unittest.TestCase):
    def test_issue_time_and_quantiles(self):
        source = ROOT / "data/ETTh1.csv"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         json.loads((ROOT / "data/data_source.json").read_text())["sha256"])
        data = pd.read_csv(source, parse_dates=["date"])
        trace = pd.read_csv(RESULTS / "chronos/token_trace.csv", parse_dates=["timestamp"])
        np.testing.assert_array_equal(trace.timestamp, data.date.iloc[11520-128:11520])
        np.testing.assert_allclose(trace.ot_c, data.OT.iloc[11520-128:11520], rtol=1e-6)
        for name in ["chronos", "lag"]:
            paths = np.load(RESULTS / name / "samples.npy", allow_pickle=False)
            report = pd.read_csv(RESULTS / name / "quantiles.csv", parse_dates=["timestamp"])
            self.assertEqual(paths.shape, (128, 12))
            np.testing.assert_array_equal(report.timestamp, data.date.iloc[11520:11532])
            np.testing.assert_allclose(np.quantile(paths, [.1,.5,.9], axis=0).T,
                                       report[["q10","q50","q90"]].to_numpy(), rtol=1e-6)

    def test_lag_first_conditional(self):
        head = json.loads((RESULTS / "lag/first_step.json").read_text())
        self.assertGreater(head["scale"], 0)
        q = t.ppf([.1,.5,.9], head["df"], loc=head["loc"], scale=head["scale"])
        np.testing.assert_allclose(q, [head["analytic_q10"],head["analytic_q50"],head["analytic_q90"]])

    def test_encoder_masks_and_saved_patch_shapes(self):
        with np.load(RESULTS / "chronos/attention.npz") as arrays:
            weights = arrays["weights"]
            self.assertEqual(weights.shape, (2,129,129))
            np.testing.assert_allclose(weights.sum(-1), 1, atol=2e-5)
            self.assertEqual(int(arrays["tokens"][-1]), 1)
            self.assertTrue(arrays["mask"].all())
        with np.load(RESULTS / "moirai/embeddings.npz") as arrays:
            for size in [8,16,32,64,128]:
                self.assertEqual(arrays[f"p{size}"].shape, (128//size,384))
                self.assertTrue(np.isfinite(arrays[f"p{size}"]).all())


    def test_hourly_margins_and_path_bounds(self):
        """The same hourly draws can imply different risks over a night."""
        paths = np.load(RESULTS / "chronos/samples.npy", allow_pickle=False)
        sorted_paths = np.sort(paths, axis=0)
        marginal = (paths > 10).sum(axis=0)
        np.testing.assert_array_equal(marginal, [5, 11, 16, 23, 21, 17, 25, 24, 31, 41, 55, 67])
        self.assertEqual(int(marginal.sum()), 336)
        self.assertEqual(int((paths > 10).any(axis=1).sum()), 82)
        self.assertEqual(int((sorted_paths > 10).any(axis=1).sum()), 67)
        # Spread hot readings cyclically over rows to attain the other bound.
        offset, spread = 0, np.empty_like(paths)
        for h, count in enumerate(marginal):
            spread[:, h] = np.roll(sorted_paths[::-1, h], offset)
            offset += int(count)
        self.assertEqual(int((spread > 10).any(axis=1).sum()), 128)
        np.testing.assert_array_equal(sorted_paths, np.sort(spread, axis=0))

    def test_coverage_and_width_chapter_one(self):
        """Check Table 2.4 using the Chapter 1 forecasts, not the 12-hour lab."""
        source = RESULTS / "chapter01/chronos_t5_small_forecasts.csv"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),
                         "1867c308c38f17c15212eba4abeac32ee1e9f36ce542b8e0b141e964ee5edce5")
        zoo = pd.read_csv(source)
        native = zoo.horizon <= 64
        hits = zoo.actual.between(zoo.lo80, zoo.hi80)
        width = zoo.hi80 - zoo.lo80
        self.assertEqual(hits[native].groupby(zoo.origin_index).sum().tolist(), [48, 45, 3])
        self.assertEqual(hits[~native].groupby(zoo.origin_index).sum().tolist(), [0, 0, 1])
        for used, n, hit_count, pct, avg in [
            (native, 192, 96, 50., 3.36), (~native, 96, 1, 1.04, 1.08),
            (zoo.horizon > 0, 288, 97, 33.68, 2.60)
        ]:
            self.assertEqual((int(used.sum()), int(hits[used].sum())), (n, hit_count))
            self.assertAlmostEqual(100 * hits[used].mean(), pct, places=2)
            self.assertAlmostEqual(width[used].mean(), avg, places=2)


if __name__ == "__main__":
    unittest.main()
