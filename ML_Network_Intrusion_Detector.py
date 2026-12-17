"""CIC-IDS2017 binary intrusion detection with leakage-aware evaluation.

For independent evaluation, place multiple CIC-IDS2017 CSV capture files in data/.
The lexicographically last file is held out entirely; all earlier files train the model.
With one file, a stratified row split is used only for a smoke/demo run and is clearly
reported as non-independent.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
MAX_ROWS_PER_FILE = 100_000
DROP_NAMES = {
    "flow id", "source ip", "destination ip", "timestamp",
    "src ip", "dst ip",
}


def _clean_capture(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.loc[:, ~frame.columns.duplicated()]
    label_cols = [c for c in frame.columns if c.casefold() == "label"]
    if not label_cols:
        raise ValueError("Input CSV is missing the required Label column.")
    labels = frame.pop(label_cols[0]).astype("string").str.strip()
    valid = labels.notna() & labels.ne("")
    frame = frame.loc[valid]
    labels = labels.loc[valid]
    y = (labels.str.upper() != "BENIGN").astype("int8")
    drop_cols = [c for c in frame.columns if c.strip().casefold() in DROP_NAMES]
    frame = frame.drop(columns=drop_cols, errors="ignore")
    X = frame.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    # Do not select/drop features using an entire capture (including a future holdout).
    # Feature selection is fitted later using training partitions only.
    if X.empty:
        raise ValueError("No numeric feature columns remain after cleaning.")
    return X, y


def load_captures(data_dir: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV capture files found in {data_dir}.")
    frames, labels, groups = [], [], []
    for path in files:
        raw = pd.read_csv(path, low_memory=False, encoding_errors="replace")
        X, y = _clean_capture(raw)
        if len(X) > MAX_ROWS_PER_FILE:
            take = X.sample(MAX_ROWS_PER_FILE, random_state=RANDOM_STATE).index
            X, y = X.loc[take], y.loc[take]
        frames.append(X.reset_index(drop=True))
        labels.append(y.reset_index(drop=True))
        groups.extend([path.name] * len(X))
        print(f"Loaded {path.name}: {len(X):,} usable rows")
    features = pd.concat(frames, ignore_index=True, sort=False)
    target = pd.concat(labels, ignore_index=True)
    group_series = pd.Series(groups, name="capture_file")
    return features, target, group_series


def split_captures(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                   require_independent: bool = False, holdout_file: str | None = None):
    unique_files = sorted(groups.unique())
    if len(unique_files) >= 2:
        holdout = holdout_file or unique_files[-1]
        if holdout not in unique_files:
            raise ValueError(f"Requested holdout file {holdout!r} was not loaded.")
        train_mask = groups.ne(holdout)
        test_mask = groups.eq(holdout)
        X_train, X_test = X.loc[train_mask], X.loc[test_mask]
        y_train, y_test = y.loc[train_mask], y.loc[test_mask]
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            raise ValueError(
                "The capture-file holdout must contain both BENIGN and ATTACK labels "
                "in train and test. Add suitable CIC-IDS2017 capture files."
            )
        return X_train, X_test, y_train, y_test, f"independent capture file: {holdout}"
    if require_independent:
        raise ValueError("Independent evaluation requires at least two CSV capture files.")
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("A stratified demo split requires at least two rows per class.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test, "WARNING: row split within one capture (not independent)"


def _filter_training_features(X_train: pd.DataFrame, X_other: pd.DataFrame):
    """Select usable, non-constant columns from training data only."""
    usable = X_train.columns[X_train.notna().any(axis=0)]
    X_train = X_train.loc[:, usable]
    X_other = X_other.reindex(columns=usable)
    variable = X_train.columns[X_train.nunique(dropna=True) > 1]
    X_train = X_train.loc[:, variable]
    X_other = X_other.reindex(columns=variable)
    if X_train.empty:
        raise ValueError("No usable variable numeric features remain in the training partition.")
    return X_train, X_other


def evaluate(data_dir: Path, require_independent: bool = False,
             holdout_file: str | None = None, threshold_beta: float = 5.0) -> dict:
    if not np.isfinite(threshold_beta) or threshold_beta <= 0:
        raise ValueError("threshold_beta must be a finite number greater than zero.")
    X, y, groups = load_captures(data_dir)
    X_train, X_test, y_train, y_test, split_description = split_captures(
        X, y, groups, require_independent=require_independent,
        holdout_file=holdout_file,
    )
    # Fail with an actionable message before sklearn raises a less useful
    # stratification error on tiny or highly imbalanced training captures.
    class_counts = y_train.value_counts()
    validation_rows = int(np.ceil(len(y_train) * 0.20))
    fit_rows = len(y_train) - validation_rows
    if class_counts.min() < 2 or validation_rows < 2 or fit_rows < 2:
        raise ValueError(
            "Training captures need at least two rows per class and enough total "
            "rows for both stratified fit and validation partitions."
        )

    # Tune the decision threshold on an internal validation split of training data only.
    # The independent capture-file holdout is never used to select this threshold.
    X_fit_raw, X_valid_raw, y_fit, y_valid = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )
    X_fit, X_valid = _filter_training_features(X_fit_raw, X_valid_raw)
    def build_model():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=150, class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=2,
            )),
        ])
    threshold_model = build_model()
    threshold_model.fit(X_fit, y_fit)
    validation_scores = threshold_model.predict_proba(X_valid)[:, 1]
    precision_curve, recall_curve, thresholds = precision_recall_curve(y_valid, validation_scores)
    beta_squared = threshold_beta ** 2
    fbeta_curve = (1 + beta_squared) * precision_curve[:-1] * recall_curve[:-1] / (
        beta_squared * precision_curve[:-1] + recall_curve[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(fbeta_curve))
    decision_threshold = float(thresholds[best_index])

    # Refit feature selection, preprocessing, and classifier on all training rows.
    # The independent test capture is transformed using training-selected columns only.
    X_train_final, X_test_final = _filter_training_features(X_train, X_test)
    model = build_model()
    model.fit(X_train_final, y_train)
    probabilities = model.predict_proba(X_test_final)[:, 1]
    predictions = (probabilities >= decision_threshold).astype("int8")
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities) if y_test.nunique() == 2 else float("nan"),
        "decision_threshold": decision_threshold,
        "threshold_beta": threshold_beta,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "report": classification_report(
            y_test, predictions, labels=[0, 1], target_names=["Benign", "Attack"],
            zero_division=0,
        ),
        "split": split_description,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--require-independent", action="store_true",
                        help="Fail unless the test capture file is separate from training.")
    parser.add_argument("--holdout-file", type=str, default=None,
                        help="Exact capture filename to hold out; defaults to the last sorted filename.")
    parser.add_argument("--threshold-beta", type=float, default=5.0,
                        help="Use F-beta on training-only validation data; beta>1 favors attack recall.")
    args = parser.parse_args()
    result = evaluate(args.data_dir, require_independent=args.require_independent,
                      holdout_file=args.holdout_file, threshold_beta=args.threshold_beta)
    print("\nEvaluation split:", result["split"])
    print(f"Train rows: {result['train_rows']:,} | Test rows: {result['test_rows']:,}")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "decision_threshold"]:
        print(f"{key.upper()}: {result[key]:.4f}")
    print("\nClassification report:\n", result["report"])
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(result["confusion_matrix"])


if __name__ == "__main__":
    main()
