import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "ML_Network_Intrusion_Detector.py"


class RuntimeSmokeTest(unittest.TestCase):
    def test_training_pipeline_with_tiny_labeled_csv(self):
        # Exercise the real CLI entry point without requiring the large CIC-IDS2017 download.
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            rows = ["Flow Duration,Total Fwd Packets,Total Backward Packets,Label"]
            for i in range(120):
                label = "BENIGN" if i % 2 == 0 else "DoS"
                rows.append(f"{1000 + i * 17},{10 + i % 13},{5 + i % 7},{label}")
            (data_dir / "smoke.csv").write_text("\n".join(rows), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT)],
                cwd=tmp,
                text=True,
                capture_output=True,
                timeout=180,
            )
            self.assertEqual(
                result.returncode, 0,
                msg=f"CLI failed. stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertIn("Accuracy:", result.stdout)
            self.assertIn("Confusion matrix", result.stdout)


if __name__ == "__main__":
    unittest.main()
