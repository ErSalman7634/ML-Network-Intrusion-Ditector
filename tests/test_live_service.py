import json
import tempfile

import numpy as np
import unittest
from pathlib import Path
from unittest.mock import Mock

from live_service import append_alerts, authorize_request, deliver_webhook, score_batch


class LiveServiceTests(unittest.TestCase):
    def setUp(self):
        self.bundle = {
            "feature_names": ["Destination Port", "Flow Bytes/s"],
            "threshold": 0.5,
            "model": Mock(),
        }
        self.bundle["model"].predict_proba.return_value = np.array([[0.1, 0.9], [0.8, 0.2]])

    def test_scores_records_and_emits_minimal_alerts(self):
        alerts = score_batch(self.bundle, [
            {"Destination Port": 443, "Flow Bytes/s": 1000},
            {"Destination Port": 53, "Flow Bytes/s": 20},
        ])
        self.assertEqual([a["prediction"] for a in alerts], ["attack", "benign"])
        self.assertNotIn("Destination Port", alerts[0])
        self.assertTrue(alerts[0]["event_id"])

    def test_rejects_unknown_features(self):
        with self.assertRaisesRegex(ValueError, "Unknown features"):
            score_batch(self.bundle, [{"unexpected": 1}])

    def test_rejects_empty_and_oversized_batches(self):
        with self.assertRaises(ValueError):
            score_batch(self.bundle, [])
        with self.assertRaises(ValueError):
            score_batch(self.bundle, [{}] * 101)

    def test_alert_spool_is_jsonl_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "alerts.jsonl"
            append_alerts(path, [{"event_id": "evt-1", "prediction": "attack"}])
            self.assertEqual(json.loads(path.read_text())["event_id"], "evt-1")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_ingest_authentication_and_scope_authorization(self):
        principals = {
            "sensor-a": {"token": "a" * 40, "scopes": frozenset({"flows:write"})},
            "observer": {"token": "b" * 40, "scopes": frozenset()},
        }
        self.assertEqual(
            authorize_request("Bearer " + "a" * 40, principals),
            ("sensor-a", 202),
        )
        self.assertEqual(
            authorize_request("Bearer " + "b" * 40, principals),
            ("observer", 403),
        )
        self.assertEqual(authorize_request("Bearer " + "c" * 40, principals), (None, 401))
        self.assertEqual(authorize_request("", principals), (None, 401))

    def test_webhook_requires_https(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            deliver_webhook("http://example.invalid/hook", "x" * 32, {"event_id": "evt"})


if __name__ == "__main__":
    unittest.main()
