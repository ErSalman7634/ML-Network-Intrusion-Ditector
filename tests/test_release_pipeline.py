import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from release_pipeline import _extract, _select_features, _extract_features


class ReleasePipelineTests(unittest.TestCase):
    def test_label_cleaning_and_nonfinite_values(self):
        frame = pd.DataFrame({
            " Flow Duration ": [1, np.inf, 3],
            "Label": ["BENIGN", "DoS Hulk", ""],
            "Source IP": ["a", "b", "c"],
        })
        X, y, labels = _extract(frame)
        self.assertEqual(list(y), [0, 1])
        self.assertEqual(list(labels), ["BENIGN", "DoS Hulk"])
        self.assertNotIn("Source IP", X.columns)
        self.assertTrue(np.isnan(X.iloc[1, 0]))

    def test_training_only_feature_selection(self):
        train = pd.DataFrame({"useful": [1, 2, 3], "constant": [7, 7, 7],
                              "empty": [np.nan, np.nan, np.nan]})
        other = pd.DataFrame({"useful": [np.nan], "constant": [8], "empty": [9]})
        fitted, heldout = _select_features(train, other)
        self.assertEqual(list(fitted.columns), ["useful"])
        self.assertEqual(list(heldout.columns), ["useful"])
        self.assertTrue(pd.isna(heldout.iloc[0, 0]))

    def test_numeric_binary_labels_and_attack_categories(self):
        frame = pd.DataFrame({
            "dur": [1.0, 2.0, 3.0],
            "label": [0, 1, 1],
            "attack_cat": ["Normal", "Fuzzers", "DoS"],
        })
        X, y, labels = _extract(frame)
        self.assertEqual(list(y), [0, 1, 1])
        self.assertEqual(list(labels), ["BENIGN", "Fuzzers", "DoS"])
        self.assertEqual(list(X.columns), ["dur"])

    def test_numeric_labels_without_attack_category(self):
        frame = pd.DataFrame({"dur": [1.0, 2.0], "Label": [0, 1]})
        X, y, labels = _extract(frame)
        self.assertEqual(list(y), [0, 1])
        self.assertEqual(list(labels), ["BENIGN", "ATTACK"])

    def test_unlabelled_inference_schema(self):
        X, _, _ = _extract_features(pd.DataFrame({
            "Flow Duration": [12, 15],
            "Source IP": ["10.0.0.1", "10.0.0.2"],
        }))
        self.assertEqual(list(X.columns), ["Flow Duration"])
        self.assertEqual(len(X), 2)

    def test_rejects_oversized_input(self):
        from release_pipeline import _read_csv, MAX_INPUT_BYTES
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oversized.csv"
            path.write_bytes(b"x" * (MAX_INPUT_BYTES + 1))
            with self.assertRaises(ValueError):
                _read_csv(path)


if __name__ == "__main__":
    unittest.main()
