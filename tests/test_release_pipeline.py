import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

from release_pipeline import _extract, _select_features, _extract_features, train_and_evaluate, infer, _release_gate_results, _new_model, _threshold_at_fpr_limit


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

    def test_repeated_header_rows_are_not_mislabeled_as_attacks(self):
        frame = pd.DataFrame({
            "Flow Duration": [1, "Flow Duration", 3],
            "Label": ["BENIGN", "Label", "DoS Hulk"],
        })
        X, y, labels = _extract(frame)
        self.assertEqual(list(y), [0, 1])
        self.assertEqual(list(labels), ["BENIGN", "DoS Hulk"])

    def test_cicflowmeter_feature_aliases_are_harmonized(self):
        from release_pipeline import _canonicalize_columns
        older = _canonicalize_columns(pd.DataFrame({
            " Total Fwd Packets ": [10],
            " Flow Byts/s ": [100.0],
            " Fwd Pkt Len Max ": [120],
        }))
        newer = _canonicalize_columns(pd.DataFrame({
            "Tot Fwd Pkts": [10],
            "Flow Bytes/s": [100.0],
            "Fwd Packet Length Max": [120],
        }))
        self.assertEqual(list(older.columns), list(newer.columns))
        self.assertEqual(list(older.columns), [
            "Total Fwd Packets", "Flow Bytes/s", "Fwd Packet Length Max"
        ])

    def test_training_uses_intersection_of_capture_schemas(self):
        from release_pipeline import load_training
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({
                "shared": [1, 2, 3, 4],
                "only_first": [10, 20, 30, 40],
                "Label": ["BENIGN", "Attack", "BENIGN", "Attack"],
            }).to_csv(root / "first.csv", index=False)
            pd.DataFrame({
                "shared": [5, 6, 7, 8],
                "only_second": [50, 60, 70, 80],
                "Label": ["BENIGN", "Attack", "BENIGN", "Attack"],
            }).to_csv(root / "second.csv", index=False)
            X, y = load_training(root)
            self.assertEqual(list(X.columns), ["shared"])
            self.assertEqual(len(X), 8)
            self.assertEqual(len(y), 8)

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

    def test_categorical_features_are_encoded_and_unknown_values_are_safe(self):
        frame = pd.DataFrame({
            "id": list(range(20)),
            "dur": [float(i) for i in range(20)],
            "proto": ["tcp" if i % 2 else "udp" for i in range(20)],
            "service": ["http" if i % 3 else "-" for i in range(20)],
            "state": ["FIN" if i % 2 else "CON" for i in range(20)],
            "Label": ["BENIGN" if i % 2 else "Attack" for i in range(20)],
        })
        X, y, _ = _extract(frame)
        self.assertNotIn("id", X.columns)
        self.assertEqual(X["proto"].dtype, object)
        model = _new_model()
        model.fit(X, y)
        unseen = pd.DataFrame({
            "dur": [21.0],
            "proto": ["icmp"],
            "service": ["dns"],
            "state": ["NEW"],
        })
        probabilities = model.predict_proba(unseen)
        self.assertEqual(probabilities.shape, (1, 2))
        self.assertTrue(np.isfinite(probabilities).all())

    def test_unlabelled_inference_schema(self):
        X, _, _ = _extract_features(pd.DataFrame({
            "Flow Duration": [12, 15],
            "Source IP": ["10.0.0.1", "10.0.0.2"],
        }))
        self.assertEqual(list(X.columns), ["Flow Duration"])
        self.assertEqual(len(X), 2)

    def test_inference_canonicalizes_cicflowmeter_aliases(self):
        X, _, _ = _extract_features(pd.DataFrame({
            "Tot Fwd Pkts": [2, 4],
            "Flow Byts/s": [100.0, 200.0],
        }))
        self.assertEqual(list(X.columns), ["Total Fwd Packets", "Flow Bytes/s"])

    def test_train_save_evaluate_and_offline_inference_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = root / "train"
            test_dir = root / "test"
            calibration_dir = root / "calibration"
            calibration2_dir = root / "calibration2"
            train_dir.mkdir()
            test_dir.mkdir()
            calibration_dir.mkdir()
            calibration2_dir.mkdir()

            train = pd.DataFrame({
                "Flow Duration": list(range(100)),
                "Total Fwd Packets": [i % 7 for i in range(100)],
                "Label": ["BENIGN" if i % 2 == 0 else "DoS Hulk" for i in range(100)],
            })
            test = pd.DataFrame({
                "Flow Duration": list(range(20)),
                "Total Fwd Packets": [i % 7 for i in range(20)],
                "Label": ["BENIGN" if i % 2 == 0 else "DoS Hulk" for i in range(20)],
            })
            train.to_csv(train_dir / "train.csv", index=False)
            test.to_csv(test_dir / "test.csv", index=False)
            test.to_csv(calibration_dir / "calibration.csv", index=False)
            test.to_csv(calibration2_dir / "calibration.csv", index=False)

            artifact = root / "model.joblib"
            report = root / "report.json"
            train_and_evaluate(SimpleNamespace(
                threshold_beta=5.0,
                train_dir=train_dir,
                artifact=artifact,
                report=report,
                test_dataset=[f"CIC-IDS2017={test_dir}"],
                calibration_dataset=[
                    f"CIC-IDS2018-calibration={calibration_dir}",
                    f"CIC-IDS2017-calibration={calibration2_dir}",
                ],
                label_column=None,
            ))
            self.assertTrue(artifact.is_file())
            self.assertTrue(report.is_file())
            import json
            report_data = json.loads(report.read_text(encoding="utf-8"))
            self.assertIn("zero_shot_evaluations", report_data)
            self.assertEqual(report_data["threshold_calibration"]["name"], "multi-domain calibration")
            self.assertEqual(len(report_data["threshold_calibration"]["datasets"]), 2)
            self.assertEqual(report_data["threshold_calibration"]["selected_threshold"], report_data["threshold"])
            calibration_entry = report_data["threshold_calibration"]["datasets"][0]
            self.assertIn("benign_score_quantiles", calibration_entry)
            self.assertIn("attack_score_quantiles", calibration_entry)
            self.assertIn("attack_categories", calibration_entry)
            self.assertIn("false_positive_rate_at_selected_threshold", calibration_entry)
            import joblib
            self.assertEqual(joblib.load(artifact)["metadata"]["format_version"], 2)
            evaluation = report_data["evaluations"]["CIC-IDS2017"]
            self.assertIn("score_distribution", evaluation)
            self.assertIn("threshold_diagnostics_only", evaluation)
            self.assertIn("feature_coverage", evaluation["file_sampling"][0])
            self.assertIn("release_gates", report_data)
            self.assertIn("training_attack_family_feature_diagnostics", report_data)
            self.assertFalse(report_data["release_gates_passed"])
            self.assertFalse(report_data["release_gates"]["operational_security_and_reliability"]["passed"])

            inference_input = root / "unlabelled.csv"
            pd.DataFrame({
                "Flow Duration": [1, 99],
                "Total Fwd Packets": [1, 6],
            }).to_csv(inference_input, index=False)
            output = root / "predictions.csv"
            alerts = root / "alerts.jsonl"
            infer(SimpleNamespace(
                artifact=artifact,
                input=inference_input,
                output=output,
                alerts_jsonl=alerts,
                label_column=None,
            ))
            self.assertEqual(len(pd.read_csv(output)), 2)
            self.assertTrue(alerts.is_file())

            # Inference must stream every row, even when training/evaluation sampling
            # is deliberately reduced to a tiny number for this regression test.
            large_input = root / "large-unlabelled.csv"
            large_rows = 25000
            pd.DataFrame({
                "Flow Duration": list(range(large_rows)),
                "Total Fwd Packets": [i % 7 for i in range(large_rows)],
            }).to_csv(large_input, index=False)
            full_output = root / "full-predictions.csv"
            started = time.perf_counter()
            with patch("release_pipeline.MAX_ROWS_PER_FILE", 3), patch(
                "release_pipeline.CSV_CHUNK_ROWS", 5000
            ):
                infer(SimpleNamespace(
                    artifact=artifact,
                    input=large_input,
                    output=full_output,
                    alerts_jsonl=None,
                    label_column=None,
                ))
            inference_seconds = time.perf_counter() - started
            self.assertEqual(len(pd.read_csv(full_output)), large_rows)
            self.assertLess(inference_seconds, 120.0)

            # A malformed later input must not replace a previously valid output.
            malformed = root / "malformed.csv"
            malformed.write_text("a,b\\n1,2\\n3,4,5\\n", encoding="utf-8")
            full_output.write_text("previous-valid-output\\n", encoding="utf-8")
            with patch("release_pipeline.CSV_CHUNK_ROWS", 2):
                with self.assertRaises(Exception):
                    infer(SimpleNamespace(
                        artifact=artifact,
                        input=malformed,
                        output=full_output,
                        alerts_jsonl=None,
                        label_column=None,
                    ))
            self.assertEqual(full_output.read_text(encoding="utf-8"), "previous-valid-output\\n")

    def test_large_csv_uses_deterministic_uniform_sample(self):
        from release_pipeline import _read_csv
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ordered.csv"
            pd.DataFrame({"feature": range(20), "Label": ["BENIGN"] * 10 + ["Attack"] * 10}).to_csv(
                path, index=False
            )
            with patch("release_pipeline.MAX_ROWS_PER_FILE", 3), patch(
                "release_pipeline.CSV_CHUNK_ROWS", 4
            ):
                first = _read_csv(path)
                second = _read_csv(path)
            self.assertEqual(len(first), 3)
            self.assertEqual(first["feature"].tolist(), second["feature"].tolist())
            self.assertEqual(first.attrs["source_rows"], 20)
            self.assertEqual(first.attrs["sampled_rows"], 3)
            self.assertIn("uniform random-key sample", first.attrs["sampling_method"])
            self.assertGreater(max(first["feature"]), 3)

    def test_release_gates_enforce_recall_fpr_and_extra_dataset(self):
        evaluation = {
            "CIC-IDS2017": {
                "attack_recall": 0.96, "false_positive_rate": 0.005,
                "attack_categories": {"DDoS": {"rows": 150, "recall": 0.90}},
                "file_sampling": [{"feature_coverage": 1.0}],
            },
            "CIC-IDS2018": {
                "attack_recall": 0.91, "false_positive_rate": 0.008,
                "attack_categories": {"DoS": {"rows": 120, "recall": 0.86}},
                "file_sampling": [{"feature_coverage": 1.0}],
            },
            "UNSW-NB15": {
                "attack_recall": 0.95, "false_positive_rate": 0.004,
                "attack_categories": {},
                "file_sampling": [{"feature_coverage": 1.0}],
            },
        }
        gates = _release_gate_results(evaluation)
        self.assertTrue(gates["CIC-IDS2017_attack_recall"]["passed"])
        self.assertTrue(gates["CIC-IDS2018_attack_recall"]["passed"])
        self.assertTrue(gates["CIC-IDS2017_DDoS_attack_recall"]["passed"])
        self.assertTrue(gates["additional_independent_dataset"]["passed"])
        # A separate single-dataset model or a CIC-only model cannot satisfy
        # the same-candidate, three-dataset generalization gate.
        unsw_only = {"UNSW-NB15": evaluation["UNSW-NB15"]}
        cic_only = {
            "CIC-IDS2017": evaluation["CIC-IDS2017"],
            "CIC-IDS2018": evaluation["CIC-IDS2018"],
        }
        self.assertFalse(_release_gate_results(unsw_only)["additional_independent_dataset"]["passed"])
        self.assertFalse(_release_gate_results(cic_only)["additional_independent_dataset"]["passed"])
        self.assertTrue(gates["CIC-IDS2017_feature_schema_coverage"]["passed"])
        self.assertFalse(gates["operational_security_and_reliability"]["passed"])

        low_coverage = {
            "CIC-IDS2017": {
                "attack_recall": 0.99, "false_positive_rate": 0.0,
                "attack_categories": {},
                "file_sampling": [{"feature_coverage": 0.60}],
            }
        }
        low_coverage_gates = _release_gate_results(low_coverage)
        self.assertFalse(low_coverage_gates["CIC-IDS2017_feature_schema_coverage"]["passed"])

    def test_attack_category_weights_balance_attack_families(self):
        from release_pipeline import _attack_category_sample_weights
        y = np.array([0, 0, 1, 1, 1, 1])
        categories = ["BENIGN", "BENIGN", "Fuzzers", "Fuzzers", "DoS", "DoS"]
        weights = _attack_category_sample_weights(y, categories)
        self.assertTrue(np.allclose(weights[:2], 1.0))
        # Fuzzers receive 3x and Shellcode 2x experimental multipliers.
        self.assertAlmostEqual(weights[2], 3.0 * weights[4])
        self.assertAlmostEqual(weights[3], 3.0 * weights[5])
        y_fuzz = np.array([0, 1, 1, 1, 1])
        cats_fuzz = ["BENIGN", "Fuzzers", "Fuzzers", "DoS", "DoS"]
        fuzz_weights = _attack_category_sample_weights(y_fuzz, cats_fuzz)
        self.assertAlmostEqual(fuzz_weights[1], 3.0 * fuzz_weights[3])
        y_shell = np.array([0, 1, 1, 1, 1])
        cats_shell = ["BENIGN", "Shellcode", "Shellcode", "DoS", "DoS"]
        shell_weights = _attack_category_sample_weights(y_shell, cats_shell)
        self.assertAlmostEqual(shell_weights[1], 2.0 * shell_weights[3])

    def test_attack_family_diagnostics_use_only_supplied_training_rows(self):
        from release_pipeline import _attack_family_feature_diagnostics
        X = pd.DataFrame({
            "rate": [1.0, 1.2, 9.0, 10.0, 4.0],
            "constant": [5.0, 5.0, 5.0, 5.0, 5.0],
        })
        y = np.array([0, 0, 1, 1, 1])
        categories = ["BENIGN", "BENIGN", "Fuzzers", "Fuzzers", "Shellcode"]
        result = _attack_family_feature_diagnostics(X, y, categories)
        fuzzers = result["families"]["Fuzzers"]
        self.assertEqual(fuzzers["training_rows"], 2)
        self.assertEqual(fuzzers["top_numeric_separators_vs_benign"][0]["feature"], "rate")
        self.assertGreater(
            fuzzers["top_numeric_separators_vs_benign"][0]["standardized_mean_difference_vs_benign"],
            1.0,
        )
        self.assertNotIn("constant", [
            item["feature"] for item in fuzzers["top_numeric_separators_vs_benign"]
        ])

    def test_threshold_respects_fpr_budget_and_maximizes_recall(self):
        y = np.array([0] * 1000 + [1] * 1000)
        scores = np.concatenate([
            np.linspace(0.0, 0.5, 1000),
            np.linspace(0.2, 1.0, 1000),
        ])
        threshold = _threshold_at_fpr_limit(y, scores, max_fpr=0.01)
        predictions = scores >= threshold
        observed_fpr = predictions[:1000].mean()
        observed_recall = predictions[1000:].mean()
        self.assertLessEqual(observed_fpr, 0.01)
        self.assertGreater(observed_recall, 0.50)

    def test_threshold_returns_no_alert_when_fpr_budget_is_zero(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        threshold = _threshold_at_fpr_limit(y, scores, max_fpr=0.0)
        self.assertTrue(np.isfinite(threshold))
        self.assertGreater(threshold, float(scores.max()))

    def test_threshold_keeps_valid_low_fpr_points_with_an_extreme_benign_outlier(self):
        y = np.array([0] * 1000 + [1] * 1000)
        benign = np.array([0.01] * 999 + [0.999])
        attacks = np.linspace(0.02, 0.90, 1000)
        scores = np.concatenate([benign, attacks])
        threshold = _threshold_at_fpr_limit(y, scores, max_fpr=0.01)
        predictions = scores >= threshold
        self.assertLessEqual(predictions[:1000].mean(), 0.01)
        self.assertGreaterEqual(predictions[1000:].mean(), 0.99)

    def test_wilson_interval_bounds(self):
        from release_pipeline import _wilson_interval
        interval = _wilson_interval(90, 100)
        self.assertLessEqual(interval[0], 0.9)
        self.assertGreaterEqual(interval[1], 0.9)
        self.assertIsNone(_wilson_interval(0, 0))

    def test_rejects_oversized_input(self):
        from release_pipeline import _read_csv
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oversized.csv"
            path.write_bytes(b"x" * 6)
            with patch("release_pipeline.MAX_INPUT_BYTES", 5):
                with self.assertRaises(ValueError):
                    _read_csv(path)


if __name__ == "__main__":
    unittest.main()
