import unittest

import numpy as np
import pandas as pd

from scripts.experiment_domain_balanced_rf import (
    capture_balanced_weights, engineer_flow_features, parse_specs,
)


class DomainBalancedRandomForestTests(unittest.TestCase):
    def test_each_capture_has_equal_total_weight(self):
        domains = ["large"] * 100 + ["small"] * 10
        labels = [0] * 90 + [1] * 10 + [0] * 5 + [1] * 5
        weights = capture_balanced_weights(domains, labels)
        self.assertAlmostEqual(float(weights[:100].sum()), float(weights[100:].sum()))
        self.assertAlmostEqual(float(weights.mean()), 1.0)

    def test_classes_are_balanced_inside_each_capture(self):
        domains = ["a"] * 100 + ["b"] * 10
        labels = [0] * 95 + [1] * 5 + [0] * 5 + [1] * 5
        weights = capture_balanced_weights(domains, labels)
        for start, stop in ((0, 100), (100, 110)):
            local_labels = np.asarray(labels[start:stop])
            local_weights = weights[start:stop]
            self.assertAlmostEqual(local_weights[local_labels == 0].sum(),
                                   local_weights[local_labels == 1].sum())

    def test_engineered_features_are_finite_or_missing(self):
        frame = pd.DataFrame({
            "Total Fwd Packets": [2, 0],
            "Total Backward Packets": [2, 0],
            "Total Length of Fwd Packets": [100, 0],
            "Total Length of Bwd Packets": [100, 0],
            "Flow Duration": [1_000_000, 0],
        })
        result = engineer_flow_features(frame)
        self.assertAlmostEqual(result.loc[0, "Derived Fwd Packet Share"], 0.5)
        self.assertAlmostEqual(result.loc[0, "Derived Bytes Per Packet"], 50.0)
        self.assertTrue(np.isfinite(result.select_dtypes(include=[np.number]).to_numpy()[np.isfinite(
            result.select_dtypes(include=[np.number]).to_numpy()
        )]).all())

    def test_dataset_specs_reject_duplicates(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            parse_specs(["CIC=data/a", "CIC=data/b"])


if __name__ == "__main__":
    unittest.main()
