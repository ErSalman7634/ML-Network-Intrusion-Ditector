from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
data_dir = root / "data"
data_dir.mkdir(exist_ok=True)
csv_path = data_dir / "ci_smoke.csv"
try:
    rng = np.random.default_rng(42)
    rows = 120
    labels = np.array(["BENIGN"] * 60 + ["ATTACK"] * 60)
    rng.shuffle(labels)
    frame = pd.DataFrame({
        "Flow ID": [f"flow-{i}" for i in range(rows)],
        "Source IP": ["10.0.0.1"] * rows,
        "Destination IP": ["10.0.0.2"] * rows,
        "Timestamp": ["2026-01-01 00:00:00"] * rows,
        "Flow Duration": rng.integers(100, 10000, rows),
        "Total Fwd Packets": rng.integers(1, 100, rows),
        "Total Backward Packets": rng.integers(1, 80, rows),
        "Flow Bytes/s": rng.uniform(10, 5000, rows),
        "Label": labels,
    })
    frame.to_csv(csv_path, index=False)
    result = subprocess.run(
        [sys.executable, str(root / "ML_Network_Intrusion_Detector.py")],
        cwd=root, text=True, capture_output=True, timeout=180
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if result.returncode:
        raise SystemExit(result.returncode)
    if "Accuracy:" not in result.stdout:
        raise AssertionError("Model smoke test did not print evaluation metrics.")
finally:
    csv_path.unlink(missing_ok=True)
    try:
        data_dir.rmdir()
    except OSError:
        pass
