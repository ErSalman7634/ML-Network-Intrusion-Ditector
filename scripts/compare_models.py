"""Compare Random Forest and Extra Trees under zero-shot and per-domain calibration.

Domain calibration uses labelled calibration captures that are separate from both
training and final holdouts. It is NOT zero-shot transfer and requires the operator
to know which calibration profile applies to the incoming flow source.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from release_pipeline import (  # noqa: E402
    RANDOM_STATE, _new_model, _select_features, _threshold_at_fpr_limit,
    _read_csv, _extract, load_training, evaluate_dataset, _release_gate_results,
)


def parse_specs(values: list[str], option: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} values must use NAME=FOLDER.")
        name, folder = value.split("=", 1)
        name = name.strip()
        if not name or name in parsed:
            raise ValueError(f"{option} names must be non-empty and unique: {name!r}")
        parsed[name] = Path(folder)
    return parsed


def make_candidate(kind: str):
    pipeline = _new_model()
    if kind == "random_forest":
        return pipeline
    if kind == "extra_trees":
        pipeline.set_params(classifier=ExtraTreesClassifier(
            n_estimators=400,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            min_samples_leaf=2,
            max_features="sqrt",
        ))
        return pipeline
    raise ValueError(f"Unsupported estimator: {kind}")


def fit_candidate(kind: str, X, y):
    X_fit_raw, X_valid_raw, y_fit, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_fit, X_valid = _select_features(X_fit_raw, X_valid_raw)
    threshold_model = make_candidate(kind)
    threshold_model.fit(X_fit, y_fit)
    validation_scores = threshold_model.predict_proba(X_valid)[:, 1]
    zero_shot_threshold = _threshold_at_fpr_limit(y_valid, validation_scores, 0.01)

    X_full, _ = _select_features(X, X)
    model = make_candidate(kind)
    model.fit(X_full, y)
    return model, list(X_full.columns), float(zero_shot_threshold)


def calibrate_one_domain(model, feature_names: list[str], folder: Path) -> dict:
    actual, scores, per_file = [], [], []
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No calibration CSV files found in {folder}")
    for path in files:
        X, y, _ = _extract(_read_csv(path))
        if y.nunique() != 2:
            raise ValueError(f"Calibration capture must contain both classes: {path.name}")
        score = model.predict_proba(X.reindex(columns=feature_names))[:, 1]
        actual.extend(y.tolist())
        scores.extend(score.tolist())
        per_file.append((path.name, y.to_numpy(), score))
    threshold = _threshold_at_fpr_limit(actual, scores, 0.01)
    details = []
    for filename, labels, probabilities in per_file:
        predicted = probabilities >= threshold
        benign, attacks = labels == 0, labels == 1
        details.append({
            "file": filename,
            "rows": int(len(labels)),
            "attack_recall": float(predicted[attacks].mean()) if attacks.any() else None,
            "false_positive_rate": float(predicted[benign].mean()) if benign.any() else None,
        })
    labels = np.asarray(actual, dtype="int8")
    predicted = np.asarray(scores) >= threshold
    benign, attacks = labels == 0, labels == 1
    return {
        "threshold": float(threshold),
        "rows": int(len(labels)),
        "attack_recall": float(predicted[attacks].mean()),
        "false_positive_rate": float(predicted[benign].mean()),
        "per_capture": details,
        "method": "pooled labelled calibration rows; aggregate FPR constrained to <=1%",
        "warning": "Aggregate calibration FPR does not guarantee <=1% FPR on every capture.",
    }


def run(args):
    calibration = parse_specs(args.calibration_dataset, "--calibration-dataset")
    holdouts = parse_specs(args.test_dataset, "--test-dataset")
    if not calibration or not holdouts:
        raise ValueError("At least one calibration and one holdout dataset are required.")
    X, y = load_training(args.train_dir)
    results = {}
    for kind in ("random_forest", "extra_trees"):
        model, feature_names, zero_threshold = fit_candidate(kind, X, y)
        domain_calibration = {
            name: calibrate_one_domain(model, feature_names, folder)
            for name, folder in calibration.items()
        }
        zero_shot, calibrated = {}, {}
        for name, folder in holdouts.items():
            zero_shot[name] = evaluate_dataset(
                model, feature_names, zero_threshold, folder, args.label_column
            )
            if name in domain_calibration:
                calibrated[name] = evaluate_dataset(
                    model, feature_names, domain_calibration[name]["threshold"],
                    folder, args.label_column,
                )
            else:
                calibrated[name] = zero_shot[name]
        report = {
            "estimator": kind,
            "training_rows": int(len(y)),
            "training_attack_rows": int(y.sum()),
            "feature_count": len(feature_names),
            "zero_shot_threshold": zero_threshold,
            "domain_calibration": domain_calibration,
            "zero_shot_evaluations": zero_shot,
            "domain_calibrated_evaluations": calibrated,
            "domain_calibrated_release_gates": _release_gate_results(calibrated),
            "domain_calibrated_release_gates_passed": all(
                item["passed"] for item in _release_gate_results(calibrated).values()
            ),
            "interpretation": (
                "Per-domain calibration is a labelled target-domain adaptation experiment, "
                "not zero-shot cross-dataset generalization. Select a profile only when "
                "the flow source is independently known; do not infer domain from labels."
            ),
        }
        results[kind] = report
        artifact = Path(args.output_dir) / f"{kind}-domain-calibrated.joblib"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "feature_names": feature_names,
            "threshold": zero_threshold,
            "domain_thresholds": {
                name: item["threshold"] for name, item in domain_calibration.items()
            },
            "metadata": {
                "format_version": 2,
                "estimator": kind,
                "training_dataset": str(args.train_dir),
                "calibration_is_target_domain_adaptation": True,
                "random_state": RANDOM_STATE,
                "warning": "Research artifact; not approved for production or automatic blocking.",
            },
        }, artifact)
        report["artifact"] = str(artifact)
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--calibration-dataset", action="append", required=True,
                        help="Labelled independent calibration data as NAME=FOLDER.")
    parser.add_argument("--test-dataset", action="append", required=True,
                        help="Untouched holdout as NAME=FOLDER.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/model-comparison"))
    parser.add_argument("--report", type=Path, default=Path("reports/model-comparison.json"))
    parser.add_argument("--label-column", default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
