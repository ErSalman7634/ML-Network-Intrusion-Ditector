import unittest

from scripts.compare_models import make_candidate, parse_specs


class CandidateExperimentTests(unittest.TestCase):
    def test_named_paths_are_parsed(self):
        result = parse_specs(["CIC-IDS2017=data/calibration"], "--calibration-dataset")
        self.assertEqual(str(result["CIC-IDS2017"]), "data/calibration")

    def test_duplicate_domain_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            parse_specs(["CIC=data/a", "CIC=data/b"], "--test-dataset")

    def test_both_estimators_keep_pipeline_preprocessing(self):
        for kind in ("random_forest", "extra_trees"):
            candidate = make_candidate(kind)
            self.assertIn("preprocess", candidate.named_steps)
            self.assertIn("classifier", candidate.named_steps)

    def test_unknown_estimator_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            make_candidate("unknown")


if __name__ == "__main__":
    unittest.main()
