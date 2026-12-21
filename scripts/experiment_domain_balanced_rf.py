"""Offline Random Forest experiment: capture-balanced fitting and flow-derived features.

Training weights give each capture equal total mass, then balance benign/attack
classes within that capture. Calibration is separate and labelled; final holdouts
are read only for scoring and never affect fitting or threshold selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from release_pipeline import (  # noqa: E402
    RANDOM_STATE, _new_model, _read_csv, _extract, _select_features,
    _threshold_at_fpr_limit,
)


def engineer_flow_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add bounded, identity-free ratios/log transforms from numeric flow fields."""
    result = frame.copy()
    lookup = {str(c).casefold(): c for c in result.columns}

    def numeric(name):
        col = lookup.get(name.casefold())
        if col is None:
            return None
        return pd.to_numeric(result[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    def ratio(name, numerator, denominator):
        if numerator is None or denominator is None:
            return
        value = numerator / denominator.where(denominator.abs() > 1e-12)
        result[name] = value.clip(-1e6, 1e6).replace([np.inf, -np.inf], np.nan)

    fwd_pkts = numeric("Total Fwd Packets")
    bwd_pkts = numeric("Total Backward Packets")
    fwd_bytes = numeric("Total Length of Fwd Packets")
    bwd_bytes = numeric("Total Length of Bwd Packets")
    duration = numeric("Flow Duration")
    total_pkts = None if fwd_pkts is None or bwd_pkts is None else fwd_pkts + bwd_pkts
    total_bytes = None if fwd_bytes is None or bwd_bytes is None else fwd_bytes + bwd_bytes

    ratio("Derived Fwd Packet Share", fwd_pkts, total_pkts)
    ratio("Derived Fwd Byte Share", fwd_bytes, total_bytes)
    ratio("Derived Bytes Per Packet", total_bytes, total_pkts)
    ratio("Derived Fwd Bytes Per Packet", fwd_bytes, fwd_pkts)
    ratio("Derived Bwd Bytes Per Packet", bwd_bytes, bwd_pkts)
    ratio("Derived Packets Per Second", total_pkts, None if duration is None else duration / 1e6)

    # Tree splits benefit from a compressed view of heavy-tailed flow counters.
    for name in (
        "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets",
        "Flow Bytes/s", "Flow Packets/s",
    ):
        values = numeric(name)
        if values is not None:
            result[f"Derived log1p {name}"] = np.log1p(values.clip(lower=0))
    return result


def capture_balanced_weights(domains, labels) -> np.ndarray:
    """Equal total mass per capture and equal class mass within each capture."""
    domains = pd.Series(domains).astype(str).reset_index(drop=True)
    labels = pd.Series(labels).astype(int).reset_index(drop=True)
    if len(domains) != len(labels) or len(labels) == 0:
        raise ValueError("Capture IDs and labels must be non-empty and aligned.")
    unique_domains = sorted(domains.unique())
    weights = pd.Series(np.zeros(len(labels), dtype="float64"))
    for domain in unique_domains:
        domain_mask = domains.eq(domain)
        present_classes = sorted(labels[domain_mask].unique())
        if not present_classes:
            continue
        for cls in present_classes:
            mask = domain_mask & labels.eq(cls)
            weights.loc[mask] = 1.0 / (len(unique_domains) * len(present_classes) * int(mask.sum()))
    weights *= len(weights) / weights.sum()
    return weights.to_numpy()


def load_training_with_domains(folder: Path):
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No training CSV files found in {folder}")
    frames, labels, domains = [], [], []
    for path in files:
        X, y, _ = _extract(_read_csv(path))
        if y.nunique() < 2:
            continue
        frames.append(engineer_flow_features(X).reset_index(drop=True))
        labels.append(y.reset_index(drop=True))
        domains.extend([path.name] * len(y))
    if not frames:
        raise ValueError("No training capture contains both benign and attack rows.")
    common = set(frames[0].columns)
    for frame in frames[1:]:
        common.intersection_update(frame.columns)
    columns = [column for column in frames[0].columns if column in common]
    if not columns:
        raise ValueError("Training captures have no common engineered features.")
    X = pd.concat([frame.reindex(columns=columns) for frame in frames], ignore_index=True)
    y = pd.concat(labels, ignore_index=True)
    return X, y, pd.Series(domains)


def collect_scores(model, feature_names, folder: Path):
    labels, scores = [], []
    for path in sorted(Path(folder).glob("*.csv")):
        X, y, _ = _extract(_read_csv(path))
        X = engineer_flow_features(X).reindex(columns=feature_names)
        labels.extend(y.tolist())
        scores.extend(model.predict_proba(X)[:, 1].tolist())
    if not labels or len(np.unique(labels)) != 2:
        raise ValueError(f"Calibration/holdout needs both classes: {folder}")
    return np.asarray(labels, dtype="int8"), np.asarray(scores, dtype="float64")


def evaluate_holdout(model, feature_names, threshold, folder: Path):
    """Score untouched holdout rows; no threshold or feature decisions are made here."""
    y_true, scores = collect_scores(model, feature_names, folder)
    pred = scores >= threshold
    benign, attacks = y_true == 0, y_true == 1
    tp = int((pred & attacks).sum())
    fp = int((pred & benign).sum())
    fn = int((~pred & attacks).sum())
    tn = int((~pred & benign).sum())
    return {
        "rows": int(len(y_true)),
        "attack_recall": float(tp / (tp + fn)) if tp + fn else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "attack_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "attack_f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "confusion_matrix_benign_attack": [[tn, fp], [fn, tp]],
        "threshold": float(threshold),
        "holdout_used_for_threshold_selection": False,
    }


def run(args):
    calibration = parse_specs(args.calibration_dataset)
    holdouts = parse_specs(args.test_dataset)
    if not calibration or not holdouts:
        raise ValueError("Separate calibration and holdout datasets are required.")
    X, y, domains = load_training_with_domains(args.train_dir)
    indices = np.arange(len(y))
    fit_idx, val_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    weights = capture_balanced_weights(domains.iloc[fit_idx], y.iloc[fit_idx])
    validation_model = _new_model()
    validation_model.fit(
        X.iloc[fit_idx], y.iloc[fit_idx], classifier__sample_weight=weights
    )
    validation_scores = validation_model.predict_proba(X.iloc[val_idx])[:, 1]
    threshold_from_train = _threshold_at_fpr_limit(y.iloc[val_idx], validation_scores, 0.01)

    full_weights = capture_balanced_weights(domains, y)
    model = _new_model()
    model.fit(X, y, classifier__sample_weight=full_weights)
    feature_names = list(X.columns)

    calibrated = {}
    for name, folder in calibration.items():
        y_cal, scores_cal = collect_scores(model, feature_names, folder)
        threshold = _threshold_at_fpr_limit(y_cal, scores_cal, 0.01)
        pred = scores_cal >= threshold
        benign = y_cal == 0
        attacks = y_cal == 1
        calibrated[name] = {
            "threshold": float(threshold),
            "rows": int(len(y_cal)),
            "calibration_attack_recall": float(pred[attacks].mean()),
            "calibration_false_positive_rate": float(pred[benign].mean()),
            "method": "labelled independent calibration; aggregate FPR constrained to <=1%",
        }

    evaluations = {}
    for name, folder in holdouts.items():
        selected = calibrated.get(name)
        threshold = selected["threshold"] if selected else threshold_from_train
        evaluations[name] = evaluate_holdout(model, feature_names, threshold, folder)

    gates = {
        name: {
            "required_fpr_max": 0.01,
            "observed_fpr": metrics["false_positive_rate"],
            "passed": metrics["false_positive_rate"] is not None
                      and metrics["false_positive_rate"] <= 0.01,
        }
        for name, metrics in evaluations.items()
    }
    report = {
        "estimator": "RandomForestClassifier",
        "experiment": "capture-balanced fitting + engineered flow ratios/log counters",
        "training_rows": int(len(y)),
        "training_capture_count": int(domains.nunique()),
        "training_capture_row_counts": domains.value_counts().sort_index().to_dict(),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "capture_weighting": "equal total weight per capture; equal benign/attack weight within capture",
        "training_validation_threshold": float(threshold_from_train),
        "calibration": calibrated,
        "untouched_holdout_evaluations": evaluations,
        "false_positive_gates": gates,
        "all_fpr_gates_passed": all(item["passed"] for item in gates.values()),
        "release_status": "CANDIDATE_ONLY" if all(item["passed"] for item in gates.values()) else "REJECTED_FPR_GATE",
        "warning": "Offline research only; not approved for live capture, monitoring, or automatic blocking.",
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    artifact = Path(args.artifact)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": feature_names,
        "threshold": float(max((v["threshold"] for v in calibrated.values()), default=threshold_from_train)),
        "domain_thresholds": {k: v["threshold"] for k, v in calibrated.items()},
        "metadata": {
            "format_version": 1,
            "experiment": report["experiment"],
            "warning": report["warning"],
        },
    }, artifact)
    print(json.dumps(report, indent=2))


def parse_specs(values):
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError("Dataset specs must use NAME=FOLDER.")
        name, folder = value.split("=", 1)
        if not name.strip() or name in parsed:
            raise ValueError(f"Dataset names must be non-empty and unique: {name!r}")
        parsed[name] = Path(folder)
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--calibration-dataset", action="append", required=True)
    parser.add_argument("--test-dataset", action="append", required=True)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/domain-balanced-rf.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/domain-balanced-rf.json"))
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
