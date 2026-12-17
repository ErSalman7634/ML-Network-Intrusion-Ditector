import unittest

import numpy as np
import pandas as pd

from experiments.cross_dataset_benchmark import canonicalize_features, select_threshold


class CrossDatasetBenchmarkTests(unittest.TestCase):
    def test_cicflowmeter_aliases_align_across_versions(self):
        frame = pd.DataFrame({
            "Total Fwd Packets": [1, 2],
            "Tot Fwd Pkts": [3, 4],
            "Flow Bytes/s": [5.0, 6.0],
            "Flow Byts/s": [7.0, 8.0],
            "Destination Port": [80, 443],
            "Dst Port": [8080, 8443],
        })
        result = canonicalize_features(frame)
        self.assertEqual(list(result.columns), ["tot_fwd_pkts", "flow_byts_s", "dst_port"])
        self.assertEqual(result.shape[1], 3)

    def test_threshold_meets_precision_floor_and_maximizes_recall(self):
        y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.05, 0.10, 0.20, 0.80, 0.60, 0.70, 0.90, 0.95])
        threshold, precision, recall = select_threshold(y, scores, min_precision=0.75)
        predictions = scores >= threshold
        actual_precision = (y.to_numpy()[predictions] == 1).mean()
        actual_recall = (y.to_numpy()[predictions] == 1).sum() / 4
        self.assertGreaterEqual(precision, 0.75)
        self.assertAlmostEqual(actual_precision, precision)
        self.assertAlmostEqual(actual_recall, recall)

    def test_threshold_fails_closed_when_precision_floor_unreachable(self):
        y = pd.Series([0, 0, 0, 1, 1, 1])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        with self.assertRaisesRegex(ValueError, "precision floor"):
            select_threshold(y, scores, min_precision=0.99)


if __name__ == "__main__":
    unittest.main()
