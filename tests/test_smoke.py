import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ML_Network_Intrusion_Detector import _clean_capture, split_captures, evaluate


class DataValidationTests(unittest.TestCase):
    def test_invalid_threshold_beta_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "threshold_beta"):
            evaluate(Path("unused"), threshold_beta=0)

    def test_missing_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Label"):
            _clean_capture(pd.DataFrame({"Flow Duration": [1, 2]}))

    def test_duplicate_columns_and_infinite_values_are_cleaned(self):
        frame = pd.DataFrame(
            [[1, 9, "BENIGN"], [2, np.inf, "DoS"], [3, 7, "BENIGN"], [4, 8, "DoS"]],
            columns=["Flow Duration", "Flow Duration", "Label"],
        )
        X, y = _clean_capture(frame)
        self.assertEqual(X.shape[1], 1)
        self.assertEqual(y.nunique(), 2)

    def test_feature_selection_uses_training_partition_only(self):
        from ML_Network_Intrusion_Detector import _filter_training_features

        train = pd.DataFrame({
            "variable": [1.0, 2.0, 3.0, 4.0],
            "constant": [7.0, 7.0, 7.0, 7.0],
            "all_missing": [np.nan, np.nan, np.nan, np.nan],
        })
        holdout = pd.DataFrame({
            "variable": [5.0, 6.0],
            "constant": [7.0, 8.0],
            "all_missing": [1.0, 2.0],
            "holdout_only": [9.0, 10.0],
        })
        X_train, X_holdout = _filter_training_features(train, holdout)
        self.assertEqual(list(X_train.columns), ["variable"])
        self.assertEqual(list(X_holdout.columns), ["variable"])
        self.assertEqual(X_holdout["variable"].tolist(), [5.0, 6.0])

    def test_capture_split_keeps_files_separate(self):
        X = pd.DataFrame({"f1": range(8), "f2": range(8, 16)})
        y = pd.Series([0, 1] * 4)
        groups = pd.Series(["a.csv"] * 4 + ["b.csv"] * 4)
        Xtr, Xte, ytr, yte, note = split_captures(X, y, groups, True)
        self.assertEqual(set(groups.loc[Xtr.index]), {"a.csv"})
        self.assertEqual(set(groups.loc[Xte.index]), {"b.csv"})
        self.assertIn("b.csv", note)
        self.assertEqual(ytr.nunique(), 2)
        self.assertEqual(yte.nunique(), 2)

    def test_independent_split_requires_two_files(self):
        X = pd.DataFrame({"f": range(4)})
        y = pd.Series([0, 1, 0, 1])
        groups = pd.Series(["only.csv"] * 4)
        with self.assertRaisesRegex(ValueError, "two CSV"):
            split_captures(X, y, groups, True)

    def test_tiny_training_capture_fails_with_actionable_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, offset in [("a.csv", 0), ("b.csv", 100)]:
                rows = []
                for i in range(4):
                    label = "BENIGN" if i % 2 == 0 else "DoS"
                    rows.append({
                        "Flow Duration": offset + i + 1,
                        "Total Fwd Packets": i + 1,
                        "Total Backward Packets": i + 2,
                        "Label": label,
                    })
                pd.DataFrame(rows).to_csv(root / name, index=False)
            with self.assertRaisesRegex(ValueError, "at least two rows per class"):
                evaluate(root, require_independent=True)

    def test_actual_pipeline_runs_on_two_capture_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, offset in [("a.csv", 0), ("b.csv", 100)]:
                rows = []
                for i in range(80):
                    label = "BENIGN" if i % 2 == 0 else "DoS"
                    rows.append({
                        "Flow Duration": offset + i + 1,
                        "Total Fwd Packets": (i % 11) + (0 if label == "BENIGN" else 30),
                        "Total Backward Packets": (i % 7) + 1,
                        "Label": label,
                    })
                pd.DataFrame(rows).to_csv(root / name, index=False)
            result = evaluate(root, require_independent=True)
            self.assertEqual(result["test_rows"], 80)
            self.assertIn("independent capture file", result["split"])
            self.assertGreaterEqual(result["f1"], 0)
            self.assertGreaterEqual(result["decision_threshold"], 0)
            self.assertLessEqual(result["decision_threshold"], 1)


if __name__ == "__main__":
    unittest.main()
