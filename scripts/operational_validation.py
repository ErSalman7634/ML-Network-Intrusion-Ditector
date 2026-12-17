"""Synthetic offline load, latency, concurrency, and recovery validation.

This is an engineering smoke test, not a live-network or production certification.
"""
from __future__ import annotations

import concurrent.futures
import json
import tempfile
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from release_pipeline import _new_model, _select_features, infer


def main():
    rng = np.random.default_rng(20261217)
    with tempfile.TemporaryDirectory(prefix="intrusion-ops-") as tmp:
        root = Path(tmp)
        rows = 100_000
        attack = rng.integers(0, 2, rows)
        frame = pd.DataFrame({
            "Flow Duration": rng.lognormal(7 + attack * 1.2, 1.0, rows),
            "Total Fwd Packets": rng.poisson(3 + attack * 8, rows),
            "Flow Bytes/s": rng.lognormal(5 + attack * 1.0, 1.2, rows),
            "Protocol": rng.choice(["tcp", "udp", "icmp"], rows),
        })
        source = root / "flows.csv"
        frame.to_csv(source, index=False)

        train_rows = 6000
        y = rng.integers(0, 2, train_rows)
        train = pd.DataFrame({
            "Flow Duration": rng.lognormal(7 + y * 1.2, 1.0, train_rows),
            "Total Fwd Packets": rng.poisson(3 + y * 8, train_rows),
            "Flow Bytes/s": rng.lognormal(5 + y * 1.0, 1.2, train_rows),
            "Protocol": rng.choice(["tcp", "udp", "icmp"], train_rows),
        })
        train, _ = _select_features(train, train)
        model = _new_model()
        model.fit(train, y)
        artifact = root / "model.joblib"
        joblib.dump({
            "model": model,
            "feature_names": list(train.columns),
            "threshold": 0.5,
            "metadata": {"format_version": 2},
        }, artifact)

        results = []
        for count in (25_000, 100_000):
            input_path = root / f"input-{count}.csv"
            frame.iloc[:count].to_csv(input_path, index=False)
            durations = []
            for repeat in range(3):
                output = root / f"pred-{count}-{repeat}.csv"
                started = time.perf_counter()
                infer(SimpleNamespace(
                    artifact=artifact, input=input_path, output=output,
                    alerts_jsonl=None, label_column=None,
                ))
                elapsed = time.perf_counter() - started
                actual = len(pd.read_csv(output))
                if actual != count:
                    raise AssertionError(f"Expected {count} predictions, got {actual}")
                durations.append(elapsed)
            median = float(np.median(durations))
            results.append({
                "rows": count,
                "repeats": len(durations),
                "median_seconds": median,
                "rows_per_second": float(count / median),
                "max_seconds": float(max(durations)),
            })
            if count == 100_000 and max(durations) > 180:
                raise AssertionError("100k-row inference exceeded 180-second CI limit")

        # Concurrent calls use separate outputs and must each emit every row.
        def concurrent_run(index):
            output = root / f"concurrent-{index}.csv"
            infer(SimpleNamespace(
                artifact=artifact, input=source, output=output,
                alerts_jsonl=None, label_column=None,
            ))
            return len(pd.read_csv(output))

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            concurrent_counts = list(pool.map(concurrent_run, range(2)))
        if concurrent_counts != [rows, rows]:
            raise AssertionError(f"Concurrent inference lost rows: {concurrent_counts}")

        # Inject a malformed later chunk. A prior valid output must remain intact.
        valid_output = root / "recovery.csv"
        valid_output.write_text("previous-valid-output\n", encoding="utf-8")
        malformed = root / "malformed.csv"
        malformed.write_text("a,b\n1,2\n3,4,5\n", encoding="utf-8")
        failure_observed = False
        try:
            infer(SimpleNamespace(
                artifact=artifact, input=malformed, output=valid_output,
                alerts_jsonl=None, label_column=None,
            ))
        except Exception:
            failure_observed = True
        if not failure_observed:
            raise AssertionError("Malformed input did not trigger failure")
        if valid_output.read_text(encoding="utf-8") != "previous-valid-output\n":
            raise AssertionError("Failed inference corrupted the previous output")

        report = {
            "status": "PASS",
            "scope": "synthetic offline CSV inference only",
            "latency_load": results,
            "concurrent_workers": 2,
            "concurrent_row_counts": concurrent_counts,
            "failure_recovery": "PASS: malformed input preserved previous output",
            "limitations": [
                "No live packet capture or network alert delivery was tested.",
                "No production hardware, sustained soak, adversarial traffic, or external SIEM was tested.",
                "Joblib artifacts must only be loaded from trusted sources.",
            ],
        }
        Path("operational-validation-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
