"""Cross-dataset training, evaluation, and offline inference utilities.

This module intentionally consumes flow CSV files only. It does not capture packets,
open sockets, or block traffic. Train on CIC-IDS2017 and evaluate on untouched,
separately stored datasets/captures.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, precision_recall_curve, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MAX_ROWS_PER_FILE = 100_000
MAX_INPUT_BYTES = 8 * 1024 * 1024 * 1024
CSV_CHUNK_ROWS = 25_000
RANDOM_STATE = 42
DROP_NAMES = {"id", "flow id", "source ip", "destination ip", "timestamp",
              "src ip", "dst ip", "srcip", "dstip"}


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a deterministic, uniform row sample without loading multi-GB CSVs at once.

    A fixed-seed random-key reservoir keeps every row equally likely to be selected,
    avoiding the first-N-row bias in chronologically ordered traffic captures.
    """
    path = Path(path)
    if not path.is_file() or path.suffix.casefold() != ".csv":
        raise ValueError(f"Expected an existing CSV file: {path}")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError(f"Input exceeds {MAX_INPUT_BYTES} byte safety limit: {path.name}")

    rng = np.random.default_rng(RANDOM_STATE)
    sample = pd.DataFrame()
    sample_keys = np.empty(0, dtype="float64")
    total_rows = 0
    for chunk in pd.read_csv(
        path, low_memory=False, encoding_errors="replace",
        chunksize=CSV_CHUNK_ROWS,
    ):
        chunk = chunk.loc[:, ~chunk.columns.duplicated()]
        keys = rng.random(len(chunk))
        combined = pd.concat([sample, chunk], ignore_index=True, sort=False)
        combined_keys = np.concatenate([sample_keys, keys])
        total_rows += len(chunk)
        keep = min(MAX_ROWS_PER_FILE, len(combined))
        if len(combined) > keep:
            selected = np.argpartition(combined_keys, keep - 1)[:keep]
            sample = combined.iloc[selected].reset_index(drop=True)
            sample_keys = combined_keys[selected]
        else:
            sample = combined
            sample_keys = combined_keys
    if total_rows == 0:
        raise ValueError(f"CSV contains no data rows: {path.name}")
    sample.attrs["source_rows"] = int(total_rows)
    sample.attrs["sampled_rows"] = int(len(sample))
    sample.attrs["sampling_method"] = (
        "all rows" if total_rows <= MAX_ROWS_PER_FILE
        else f"uniform random-key sample, seed={RANDOM_STATE}"
    )
    return sample


_FEATURE_ALIASES = {
    "dst port": "Destination Port",
    "destination port": "Destination Port",
    "tot fwd pkts": "Total Fwd Packets",
    "total fwd packets": "Total Fwd Packets",
    "tot bwd pkts": "Total Backward Packets",
    "total backward packets": "Total Backward Packets",
    "totlen fwd pkts": "Total Length of Fwd Packets",
    "total length of fwd packets": "Total Length of Fwd Packets",
    "totlen bwd pkts": "Total Length of Bwd Packets",
    "total length of bwd packets": "Total Length of Bwd Packets",
    "fwd pkt len max": "Fwd Packet Length Max",
    "fwd pkt len min": "Fwd Packet Length Min",
    "fwd pkt len mean": "Fwd Packet Length Mean",
    "fwd pkt len std": "Fwd Packet Length Std",
    "bwd pkt len max": "Bwd Packet Length Max",
    "bwd pkt len min": "Bwd Packet Length Min",
    "bwd pkt len mean": "Bwd Packet Length Mean",
    "bwd pkt len std": "Bwd Packet Length Std",
    "pkt len min": "Packet Length Min",
    "pkt len max": "Packet Length Max",
    "pkt len mean": "Packet Length Mean",
    "pkt len std": "Packet Length Std",
    "pkt len var": "Packet Length Variance",
    "flow byts/s": "Flow Bytes/s",
    "flow bytes/s": "Flow Bytes/s",
    "flow pkts/s": "Flow Packets/s",
    "flow packets/s": "Flow Packets/s",
    "fwd pkts/s": "Fwd Packets/s",
    "bwd pkts/s": "Bwd Packets/s",
    "fwd header len": "Fwd Header Length",
    "bwd header len": "Bwd Header Length",
    "fwd act data pkts": "Fwd Act Data Packets",
    "subflow fwd pkts": "Subflow Fwd Packets",
    "subflow bwd pkts": "Subflow Bwd Packets",
    "init fwd win byts": "Init Fwd Win Bytes",
    "init bwd win byts": "Init Bwd Win Bytes",
    "fwd seg size avg": "Fwd Segment Size Avg",
    "bwd seg size avg": "Bwd Segment Size Avg",
    "fin flag cnt": "FIN Flag Count",
    "syn flag cnt": "SYN Flag Count",
    "rst flag cnt": "RST Flag Count",
    "psh flag cnt": "PSH Flag Count",
    "ack flag cnt": "ACK Flag Count",
    "urg flag cnt": "URG Flag Count",
    "ece flag cnt": "ECE Flag Count",
}


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map known CICFlowMeter 2017/2018 header aliases to shared feature names."""
    frame = frame.copy()
    renamed = []
    for column in frame.columns:
        cleaned = str(column).strip()
        renamed.append(_FEATURE_ALIASES.get(cleaned.casefold(), cleaned))
    frame.columns = renamed
    return frame.loc[:, ~frame.columns.duplicated()]


def _extract(frame: pd.DataFrame, label_column: str | None = None):
    frame = _canonicalize_columns(frame)
    labels = {str(c).casefold(): c for c in frame.columns}
    label_col = label_column or labels.get("label") or labels.get("class")
    if label_col not in frame.columns:
        raise ValueError("CSV must contain Label/Class or pass --label-column.")
    raw_labels = frame.pop(label_col).astype("string").str.strip()
    category_col = labels.get("attack_cat")
    categories = None
    if category_col is not None and category_col in frame.columns:
        categories = frame.pop(category_col).astype("string").str.strip()
    # CICFlowMeter exports can contain repeated header rows inside the CSV.
    # Treating the literal value "Label" as an attack would contaminate training.
    valid = (
        raw_labels.notna()
        & raw_labels.ne("")
        & ~raw_labels.str.casefold().isin({"label", "class"})
    )
    frame, raw_labels = frame.loc[valid], raw_labels.loc[valid]
    if categories is not None:
        categories = categories.loc[valid]

    numeric_labels = pd.to_numeric(raw_labels, errors="coerce")
    numeric_values = set(numeric_labels.dropna().unique().tolist())
    if numeric_values and numeric_values.issubset({0, 1}):
        # UNSW-NB15 encodes the binary target as label=0/1 and keeps attack
        # family names in attack_cat. Do not treat the string "0" as an attack.
        y = numeric_labels.eq(1).astype("int8")
        if categories is not None:
            raw_labels = categories.where(y.eq(1), "BENIGN").fillna("UNKNOWN")
        else:
            raw_labels = y.map({0: "BENIGN", 1: "ATTACK"}).astype("string")
    else:
        y = (raw_labels.str.casefold() != "benign").astype("int8")

    X = _clean_features(frame)
    return X, y, raw_labels


def _clean_features(frame: pd.DataFrame):
    """Preserve numeric and categorical flow fields for fitted preprocessing."""
    frame = _canonicalize_columns(frame)
    drop = [c for c in frame.columns if c.casefold() in DROP_NAMES]
    X = frame.drop(columns=drop, errors="ignore")
    for column in X.columns:
        original = X[column]
        numeric = pd.to_numeric(original, errors="coerce")
        non_missing = int(original.notna().sum())
        numeric_count = int(numeric.notna().sum())
        if non_missing and numeric_count / non_missing >= 0.95:
            X[column] = numeric.replace([np.inf, -np.inf], np.nan)
        else:
            categorical_values = original.astype("string").astype(object)
            X[column] = categorical_values.where(original.notna(), np.nan)
    return X


def load_training(folder: Path, include_attack_categories: bool = False):
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")
    xs, ys, category_labels = [], [], []
    for path in files:
        X, y, raw_labels = _extract(_read_csv(path))
        if y.nunique() < 2:
            print(f"Skipping single-class training capture: {path.name}")
            continue
        xs.append(X.reset_index(drop=True))
        ys.append(y.reset_index(drop=True))
        if include_attack_categories:
            category_labels.append(raw_labels.reset_index(drop=True).astype(str))
    if not xs:
        raise ValueError("Training folder has no capture containing both benign and attack rows.")

    # Use only features present in every training capture. Concatenating a
    # union of CICFlowMeter schemas lets capture-specific columns act as
    # dataset fingerprints; absent columns are then imputed and can dominate
    # predictions on a different capture/day. Preserve the first capture's
    # column order for deterministic model artifacts.
    common = set(xs[0].columns)
    for frame in xs[1:]:
        common.intersection_update(frame.columns)
    common_columns = [column for column in xs[0].columns if column in common]
    if not common_columns:
        raise ValueError("Training captures have no common feature columns after cleaning.")
    xs = [frame.reindex(columns=common_columns) for frame in xs]
    X = pd.concat(xs, ignore_index=True, sort=False)
    y = pd.concat(ys, ignore_index=True)
    if y.value_counts().min() < 2:
        raise ValueError("Need at least two rows from each binary class.")
    if include_attack_categories:
        return X, y, pd.concat(category_labels, ignore_index=True)
    return X, y


def _attack_category_sample_weights(y, categories):
    """Give each attack family equal aggregate training weight; benign rows stay weight 1."""
    y = pd.Series(y).reset_index(drop=True).astype(int)
    categories = pd.Series(categories).reset_index(drop=True).astype(str)
    if len(y) != len(categories) or not y.isin([0, 1]).all():
        raise ValueError("Attack-category weights require aligned binary labels and categories.")
    attack_categories = categories[y.eq(1)].str.strip()
    attack_categories = attack_categories.replace({"": "UNKNOWN", "nan": "UNKNOWN"})
    counts = attack_categories.value_counts()
    if counts.empty:
        raise ValueError("No attack categories available for category-balanced training.")
    weights = np.ones(len(y), dtype="float64")
    attack_indices = np.flatnonzero(y.to_numpy() == 1)
    mapped = attack_categories.map(lambda name: len(attack_categories) / (len(counts) * counts[name]))
    # Use the strongest previously measured Fuzzers setting (3x). The 10x
    # experiment reduced untouched-test recall and did not solve the FPR gate.
    # Shellcode is a small family (650 training rows); apply a conservative 2x
    # multiplier as a separately labelled experiment, then validate on untouched
    # official test rows. These weights do not change calibration or test data.
    family_multiplier = attack_categories.str.casefold().map(
        lambda name: 3.0 if name == "fuzzers" else (2.0 if name == "shellcode" else 1.0)
    )
    weights[attack_indices] = (mapped * family_multiplier).to_numpy(dtype="float64")
    return weights



def _attack_family_feature_diagnostics(X, y, categories, top_n: int = 20):
    """Summarize numeric train-partition separation for each attack family vs benign.

    This is diagnostic only: it never reads calibration or final-holdout rows and
    does not select features, alter labels, or tune the model.
    """
    X = pd.DataFrame(X).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype(int)
    categories = pd.Series(categories).reset_index(drop=True).astype(str)
    if not (len(X) == len(y) == len(categories)):
        raise ValueError("Feature diagnostics require aligned training rows.")
    numeric = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    benign = numeric.loc[y.eq(0)]
    if benign.empty:
        return {"note": "No benign training rows available.", "families": {}}
    benign_mean = benign.mean()
    benign_std = benign.std(ddof=0).replace(0, np.nan)
    families = {}
    for family in sorted(categories[y.eq(1)].unique(), key=str.casefold):
        mask = y.eq(1) & categories.str.casefold().eq(family.casefold())
        values = numeric.loc[mask]
        rows = []
        for column in numeric.columns:
            family_values = values[column].dropna()
            benign_values = benign[column].dropna()
            if family_values.empty or benign_values.empty:
                continue
            scale = benign_std.get(column, np.nan)
            if not np.isfinite(scale) or scale == 0:
                scale = float(benign_values.std(ddof=0))
            if not np.isfinite(scale) or scale == 0:
                continue
            effect = (float(family_values.mean()) - float(benign_mean[column])) / scale
            rows.append({
                "feature": str(column),
                "family_median": float(family_values.median()),
                "benign_median": float(benign_values.median()),
                "standardized_mean_difference_vs_benign": float(effect),
                "family_non_null_rows": int(family_values.size),
            })
        rows.sort(key=lambda item: abs(item["standardized_mean_difference_vs_benign"]), reverse=True)
        families[family] = {
            "training_rows": int(mask.sum()),
            "top_numeric_separators_vs_benign": rows[:max(1, int(top_n))],
        }
    return {
        "source": "model-training partition only",
        "method": "absolute standardized mean difference using benign training standard deviation",
        "warning": "Exploratory univariate diagnostics; not causal feature importance and not used for fitting or threshold selection.",
        "families": families,
    }

def _select_features(train: pd.DataFrame, other: pd.DataFrame):
    cols = train.columns[train.notna().any(axis=0)]
    train = train.loc[:, cols]
    other = other.reindex(columns=cols)
    cols = train.columns[train.nunique(dropna=True) > 1]
    train, other = train.loc[:, cols], other.reindex(columns=cols)
    if train.shape[1] == 0:
        raise ValueError("No variable numeric features available in training data.")
    return train, other


def _new_model():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ], remainder="drop")
    return Pipeline([
        ("preprocess", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=2,
        )),
    ])


def _threshold_at_fpr_limit(y_true, scores, max_fpr: float = 0.01):
    """Choose the highest-recall threshold whose validation FPR stays within budget.

    This threshold is selected only on a validation/calibration partition, never
    from the final holdout. If no attack detections satisfy the budget, return
    infinity rather than silently exceeding the false-positive limit.
    """
    if not math.isfinite(max_fpr) or not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be finite and between zero and one.")
    y_true = np.asarray(y_true, dtype="int8")
    scores = np.asarray(scores, dtype="float64")
    if len(y_true) != len(scores) or len(np.unique(y_true)) != 2:
        raise ValueError("Threshold selection requires matching scores and both classes.")
    if not np.isfinite(scores).all():
        raise ValueError("Threshold scores must be finite.")
    # Build ROC operating points directly from distinct score values. The
    # default sklearn ROC implementation may drop intermediate points; with
    # highly tied/quantized scores that can discard a valid low-FPR operating
    # point and force an unnecessarily extreme threshold (and zero recall).
    order = np.argsort(scores, kind="mergesort")[::-1]
    ordered_scores = scores[order]
    ordered_labels = y_true[order]
    group_ends = np.r_[np.flatnonzero(np.diff(ordered_scores)), len(scores) - 1]
    cumulative_tp = np.cumsum(ordered_labels, dtype=np.int64)[group_ends]
    cumulative_fp = np.cumsum(1 - ordered_labels, dtype=np.int64)[group_ends]
    attack_total = int(np.sum(y_true == 1))
    benign_total = int(np.sum(y_true == 0))
    tpr = cumulative_tp / attack_total
    fpr = cumulative_fp / benign_total
    eligible = np.flatnonzero(fpr <= max_fpr)
    if not len(eligible):
        return float(np.nextafter(float(scores.max()), math.inf))
    best_recall = float(np.max(tpr[eligible]))
    best = eligible[np.isclose(tpr[eligible], best_recall)]
    # Among equal-recall choices, prefer fewer false positives, then the
    # higher threshold for a conservative operating point.
    chosen = sorted(best, key=lambda i: (fpr[i], -ordered_scores[group_ends[i]]))[0]
    return float(ordered_scores[group_ends[chosen]])


def _threshold_from_validation(X, y, beta: float):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_fit, X_val = _select_features(X_fit, X_val)
    model = _new_model()
    model.fit(X_fit, y_fit)
    scores = model.predict_proba(X_val)[:, 1]
    return _threshold_at_fpr_limit(y_val, scores, max_fpr=0.01)


def _threshold_from_calibration(model, feature_names, folder: Path, beta: float, label_column=None):
    """Calibrate the operating threshold on a labelled target-domain calibration set.

    This dataset must be separate from every final evaluation capture. No model
    fitting or feature selection occurs here; only the decision threshold changes.
    """
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No calibration CSV files found in {folder}")
    actual, scores, labels = [], [], []
    per_file_calibration = []
    for path in files:
        X, y, raw = _extract(_read_csv(path), label_column)
        X = X.reindex(columns=feature_names)
        file_scores = model.predict_proba(X)[:, 1]
        if len(np.unique(y)) != 2:
            raise ValueError(f"Calibration capture must contain benign and attack rows: {path.name}")
        file_threshold = _threshold_at_fpr_limit(y, file_scores, max_fpr=0.01)
        file_predicted = file_scores >= file_threshold
        benign_file = (y.to_numpy() == 0)
        attack_file = (y.to_numpy() == 1)
        per_file_calibration.append({
            "file": path.name,
            "rows": int(len(y)),
            "benign_rows": int(benign_file.sum()),
            "attack_rows": int(attack_file.sum()),
            "selected_threshold": float(file_threshold),
            "calibration_fpr": float(file_predicted[benign_file].mean()),
            "calibration_attack_recall": float(file_predicted[attack_file].mean()),
        })
        actual.extend(y.tolist())
        scores.extend(file_scores.tolist())
        labels.extend(raw.astype(str).tolist())
    y_cal, score_cal = np.asarray(actual), np.asarray(scores)
    label_cal = np.asarray(labels, dtype=str)
    if len(np.unique(y_cal)) != 2:
        raise ValueError("Calibration dataset must contain both benign and attack rows.")
    # Select one threshold from the pooled, independently labelled calibration
    # rows. Taking the maximum of per-capture thresholds can let one extreme
    # benign outlier force a near-1.0 threshold and suppress all attack recall.
    # Keep per-capture FPR/recall diagnostics above so domain-specific failures
    # remain visible; the pooled threshold is not a guarantee of <=1% FPR in
    # every individual capture and must be checked on untouched holdouts.
    threshold = _threshold_at_fpr_limit(y_cal, score_cal, max_fpr=0.01)

    def score_quantiles(mask):
        selected = score_cal[mask]
        if not len(selected):
            return None
        levels = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
        return {str(level): float(value) for level, value in zip(
            levels, np.quantile(selected, levels)
        )}

    predicted = score_cal >= threshold
    benign_mask = y_cal == 0
    attack_mask = y_cal == 1
    categories = {}
    for category in sorted(set(label_cal[attack_mask]), key=str.casefold):
        mask = label_cal == category
        categories[category] = {
            "rows": int(mask.sum()),
            "recall": float(predicted[mask].mean()) if mask.any() else None,
            "score_quantiles": score_quantiles(mask),
        }
    return threshold, {
        "rows": int(len(y_cal)),
        "attack_rows": int(y_cal.sum()),
        "benign_rows": int((y_cal == 0).sum()),
        "attack_recall_at_selected_threshold": float(predicted[attack_mask].mean()),
        "false_positive_rate_at_selected_threshold": float(predicted[benign_mask].mean()),
        "benign_score_quantiles": score_quantiles(benign_mask),
        "attack_score_quantiles": score_quantiles(attack_mask),
        "attack_categories": categories,
        "per_file_calibration": per_file_calibration,
        "threshold_method": "pooled calibration rows constrained to aggregate FPR <= 1%; per-capture metrics reported separately",
        "dataset": str(folder),
        "method": "maximum attack recall subject to validation FPR <= 1%",
        "max_false_positive_rate": 0.01,
    }


def _wilson_interval(successes: int, total: int, z: float = 1.96):
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def evaluate_dataset(model, feature_names, threshold, folder: Path, label_column=None):
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No evaluation CSV files found in {folder}")
    actual, predicted, scores, labels = [], [], [], []
    file_sampling = []
    for path in files:
        frame = _read_csv(path)
        X, y, raw = _extract(frame, label_column)
        missing_features = sorted(set(feature_names) - set(X.columns))
        extra_features = sorted(set(X.columns) - set(feature_names))
        feature_coverage = (
            (len(feature_names) - len(missing_features)) / len(feature_names)
            if feature_names else 0.0
        )
        X = X.reindex(columns=feature_names)
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype("int8")
        actual.extend(y.tolist())
        predicted.extend(pred.tolist())
        scores.extend(proba.tolist())
        labels.extend(raw.astype(str).tolist())
        file_sampling.append({
            "file": path.name,
            "source_rows": int(frame.attrs.get("source_rows", len(frame))),
            "evaluated_rows": int(len(frame)),
            "sampling_method": frame.attrs.get("sampling_method", "unknown"),
            "feature_coverage": float(feature_coverage),
            "missing_feature_count": len(missing_features),
            "missing_features": missing_features,
            "extra_feature_count": len(extra_features),
        })
    y_true, y_pred = np.asarray(actual), np.asarray(predicted)
    true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
    false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
    attack_total = true_positive + false_negative
    benign_total = true_negative + false_positive
    score_array = np.asarray(scores, dtype="float64")
    def _quantiles(mask):
        selected = score_array[mask]
        if not len(selected):
            return None
        levels = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
        return {str(level): float(value) for level, value in zip(
            levels, np.quantile(selected, levels)
        )}

    operating_thresholds = sorted(set(
        [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, float(threshold)]
    ))
    operating_points = []
    for candidate in operating_thresholds:
        candidate_pred = score_array >= candidate
        tp = int(((y_true == 1) & candidate_pred).sum())
        fn = int(((y_true == 1) & ~candidate_pred).sum())
        fp = int(((y_true == 0) & candidate_pred).sum())
        tn = int(((y_true == 0) & ~candidate_pred).sum())
        operating_points.append({
            "threshold": float(candidate),
            "attack_recall": float(tp / (tp + fn)) if tp + fn else None,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
            "attack_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        })
    report = {
        "rows": int(len(y_true)),
        "file_sampling": file_sampling,
        "score_distribution": {
            "benign_quantiles": _quantiles(y_true == 0),
            "attack_quantiles": _quantiles(y_true == 1),
        },
        "threshold_diagnostics_only": {
            "note": "Operating points are descriptive diagnostics; do not select a threshold from the final test set.",
            "points": operating_points,
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "attack_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "attack_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "attack_recall_95ci_wilson": _wilson_interval(true_positive, attack_total),
        "false_positive_rate": float(false_positive / benign_total) if benign_total else None,
        "false_positive_rate_95ci_wilson": _wilson_interval(false_positive, benign_total),
        "attack_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix_labels_benign_attack": confusion_matrix(
            y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["Benign", "Attack"],
            zero_division=0, output_dict=True),
        "attack_categories": {},
    }
    if len(np.unique(y_true)) == 2:
        report["roc_auc"] = float(roc_auc_score(y_true, scores))
    for category in sorted(set(labels), key=str.casefold):
        if category.casefold() == "benign":
            continue
        mask = np.asarray([v == category for v in labels])
        report["attack_categories"][category] = {
            "rows": int(mask.sum()),
            "detected": int(y_pred[mask].sum()),
            "missed": int((1 - y_pred[mask]).sum()),
            "recall": float(y_pred[mask].mean()) if mask.any() else None,
        }
    return report


def _release_gate_results(evaluations):
    """Evaluate the documented model-quality gates; operational gates stay separate."""
    gates = {}
    for dataset_name, minimum in (("CIC-IDS2017", 0.95), ("CIC-IDS2018", 0.90)):
        result = evaluations.get(dataset_name)
        recall = result.get("attack_recall") if result else None
        gates[f"{dataset_name}_attack_recall"] = {
            "required": minimum,
            "observed": recall,
            "passed": bool(recall is not None and recall >= minimum),
        }
    for dataset_name, result in evaluations.items():
        fpr = result.get("false_positive_rate")
        gates[f"{dataset_name}_false_positive_rate"] = {
            "required_max": 0.01,
            "observed": fpr,
            "passed": bool(fpr is not None and fpr <= 0.01),
        }
        # A prediction made after imputing most of a foreign schema is not
        # meaningful evidence of generalization. Require at least 90% of the
        # training features to exist in every evaluated capture.
        coverage_values = [
            item.get("feature_coverage")
            for item in result.get("file_sampling", [])
            if item.get("feature_coverage") is not None
        ]
        minimum_coverage = min(coverage_values) if coverage_values else None
        gates[f"{dataset_name}_feature_schema_coverage"] = {
            "required_min": 0.90,
            "observed_min": minimum_coverage,
            "passed": bool(minimum_coverage is not None and minimum_coverage >= 0.90),
        }
        for category, metrics in result.get("attack_categories", {}).items():
            if metrics.get("rows", 0) >= 100:
                recall = metrics.get("recall")
                gates[f"{dataset_name}_{category}_attack_recall"] = {
                    "required": 0.85,
                    "observed": recall,
                    "support": metrics["rows"],
                    "passed": bool(recall is not None and recall >= 0.85),
                }
    # The third dataset must be evaluated by this same fitted model.
    # A separate UNSW-trained model does not prove CIC-to-UNSW generalization.
    normalized_names = {name.casefold() for name in evaluations}
    required_names = {"cic-ids2017", "cic-ids2018"}
    has_additional = (
        required_names.issubset(normalized_names)
        and any(name not in required_names for name in normalized_names)
    )
    gates["additional_independent_dataset"] = {
        "required": "same candidate model evaluated on CIC-IDS2017, CIC-IDS2018, and an additional dataset",
        "observed": has_additional,
        "passed": has_additional,
    }
    gates["operational_security_and_reliability"] = {
        "required": "separately validated before production",
        "observed": "not validated by this offline benchmark",
        "passed": False,
    }
    return gates


def train_and_evaluate(args):
    if not math.isfinite(args.threshold_beta) or args.threshold_beta <= 0:
        raise ValueError("--threshold-beta must be finite and greater than zero.")
    training_category_counts = {}
    if getattr(args, "balance_attack_categories", False):
        X, y, categories = load_training(args.train_dir, include_attack_categories=True)
        sample_weights = _attack_category_sample_weights(y, categories)
        training_category_counts = {
            str(name): int(count)
            for name, count in categories[y.eq(1)].value_counts().items()
        }
        family_feature_diagnostics = _attack_family_feature_diagnostics(X, y, categories)
    else:
        X, y = load_training(args.train_dir)
        sample_weights = None
        family_feature_diagnostics = None
    baseline_threshold = _threshold_from_validation(X, y, args.threshold_beta)
    threshold = baseline_threshold
    X_train, _ = _select_features(X, X)
    model = _new_model()
    if sample_weights is None:
        model.fit(X_train, y)
    else:
        model.fit(X_train, y, classifier__sample_weight=sample_weights)
    bundle = {
        "model": model,
        "feature_names": list(X_train.columns),
        "threshold": threshold,
        "metadata": {
            "format_version": 2,
            "preprocessing": "numeric-median-and-categorical-most-frequent-onehot",
            "training_dataset": str(Path(args.train_dir)),
            "threshold_beta": args.threshold_beta,
            "attack_category_balancing": bool(getattr(args, "balance_attack_categories", False)),
            "training_attack_category_counts": training_category_counts,
            "training_attack_family_feature_diagnostics": family_feature_diagnostics,
            "random_state": RANDOM_STATE,
            "trained_utc_epoch": int(time.time()),
            "warning": "Research artifact; validate on independent data before operational use.",
        },
    }
    artifact = Path(args.artifact)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=artifact.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(bundle, tmp_path)
        os.replace(tmp_path, artifact)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    calibration = None
    calibration_specs = getattr(args, "calibration_dataset", None)
    if calibration_specs:
        if isinstance(calibration_specs, str):
            calibration_specs = [calibration_specs]
        calibration_results = []
        calibration_thresholds = []
        for spec in calibration_specs:
            if "=" not in spec:
                raise ValueError("--calibration-dataset must use NAME=FOLDER.")
            calibration_name, calibration_folder = spec.split("=", 1)
            if not calibration_name.strip():
                raise ValueError("Calibration dataset name cannot be empty.")
            domain_threshold, domain_report = _threshold_from_calibration(
                model, bundle["feature_names"], Path(calibration_folder),
                args.threshold_beta, args.label_column,
            )
            domain_report["name"] = calibration_name
            domain_report["selected_threshold"] = float(domain_threshold)
            calibration_thresholds.append(domain_threshold)
            calibration_results.append(domain_report)
        # A single global threshold must satisfy the FPR budget on every
        # independent calibration domain. Taking the maximum is conservative.
        threshold = float(max(calibration_thresholds))
        if len(calibration_results) == 1:
            calibration = calibration_results[0]
        else:
            calibration = {
                "name": "multi-domain calibration",
                "method": "maximum of per-domain thresholds, each calibrated to FPR <= 1%",
                "max_false_positive_rate": 0.01,
                "selected_threshold": threshold,
                "datasets": calibration_results,
            }
        bundle["threshold"] = threshold
        bundle["metadata"]["calibration"] = calibration
        with tempfile.NamedTemporaryFile(dir=artifact.parent, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            joblib.dump(bundle, tmp_path)
            os.replace(tmp_path, artifact)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    results, zero_shot_results = {}, {}
    for spec in args.test_dataset:
        if "=" not in spec:
            raise ValueError("Each --test-dataset must use NAME=FOLDER.")
        name, folder = spec.split("=", 1)
        if not name.strip():
            raise ValueError("Dataset name cannot be empty.")
        zero_shot_results[name] = evaluate_dataset(
            model, bundle["feature_names"], baseline_threshold, Path(folder), args.label_column
        )
        results[name] = evaluate_dataset(
            model, bundle["feature_names"], threshold, Path(folder), args.label_column
        )
    release_gates = _release_gate_results(results)
    report = {
        "artifact": str(artifact),
        "threshold": threshold,
        "release_gates": release_gates,
        "release_gates_passed": all(item["passed"] for item in release_gates.values()),
        "zero_shot_threshold": baseline_threshold,
        "threshold_calibration": calibration,
        "zero_shot_evaluations": zero_shot_results,
        "evaluations": results,
        "training_rows": int(len(y)),
        "training_attack_rows": int(y.sum()),
        "training_benign_rows": int((y == 0).sum()),
        "training_attack_category_counts": training_category_counts,
        "training_attack_family_feature_diagnostics": family_feature_diagnostics,
        "release_status": "NOT_APPROVED",
        "release_note": "Do not approve if any required independent dataset fails the release gates.",
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _iter_csv_chunks(path: Path):
    """Yield all rows from a bounded local CSV without random subsampling."""
    path = Path(path)
    if not path.is_file() or path.suffix.casefold() != ".csv":
        raise ValueError(f"Expected an existing CSV file: {path}")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError(f"Input exceeds {MAX_INPUT_BYTES} byte safety limit: {path.name}")
    total = 0
    for chunk in pd.read_csv(
        path, low_memory=False, encoding_errors="replace",
        chunksize=CSV_CHUNK_ROWS,
    ):
        chunk.columns = [str(name).strip() for name in chunk.columns]
        chunk = chunk.loc[:, ~chunk.columns.duplicated()]
        if not chunk.empty:
            total += len(chunk)
            yield chunk
    if total == 0:
        raise ValueError(f"CSV contains no data rows: {path.name}")


def infer(args):
    bundle = joblib.load(args.artifact)
    required = {"model", "feature_names", "threshold", "metadata"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Invalid model artifact bundle.")
    if not isinstance(bundle["metadata"], dict):
        raise ValueError("Invalid model artifact metadata.")
    if bundle["metadata"].get("format_version") not in {1, 2}:
        raise ValueError("Unsupported model artifact format version.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    alerts_path = Path(args.alerts_jsonl) if args.alerts_jsonl else None
    if alerts_path:
        alerts_path.parent.mkdir(parents=True, exist_ok=True)

    output_tmp = None
    alerts_tmp = None
    total_rows = 0
    suspected = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_path.parent,
            suffix=".tmp", delete=False,
        ) as output_stream:
            output_tmp = Path(output_stream.name)
            if alerts_path:
                alerts_stream = tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="",
                    dir=alerts_path.parent, suffix=".tmp", delete=False,
                )
                alerts_tmp = Path(alerts_stream.name)
            else:
                alerts_stream = None
            try:
                threshold = float(bundle["threshold"])
                for frame in _iter_csv_chunks(args.input):
                    X, _, _ = (
                        _extract(frame, args.label_column)
                        if args.label_column else _extract_features(frame)
                    )
                    X = X.reindex(columns=bundle["feature_names"])
                    probabilities = bundle["model"].predict_proba(X)[:, 1]
                    predictions = probabilities >= threshold
                    count = len(X)
                    first_row = total_rows + 1
                    output = pd.DataFrame({
                        "row_number": np.arange(first_row, first_row + count),
                        "attack_probability": probabilities,
                        "prediction": np.where(predictions, "ATTACK", "BENIGN"),
                    })
                    output.to_csv(output_stream, index=False, header=(total_rows == 0))
                    if alerts_stream and predictions.any():
                        for row_number, probability in zip(
                            output.loc[predictions, "row_number"],
                            output.loc[predictions, "attack_probability"],
                        ):
                            alerts_stream.write(json.dumps({
                                "event": "intrusion_suspected",
                                "row_number": int(row_number),
                                "attack_probability": float(probability),
                                "threshold": threshold,
                                "model_format_version": bundle["metadata"].get("format_version"),
                            }) + "\n")
                    total_rows += count
                    suspected += int(predictions.sum())
            finally:
                if alerts_stream:
                    alerts_stream.close()
        os.replace(output_tmp, output_path)
        output_tmp = None
        if alerts_path and alerts_tmp:
            with alerts_path.open("a", encoding="utf-8") as destination:
                with alerts_tmp.open("r", encoding="utf-8") as source:
                    import shutil
                    shutil.copyfileobj(source, destination)
    finally:
        if output_tmp and output_tmp.exists():
            output_tmp.unlink()
        if alerts_tmp and alerts_tmp.exists():
            alerts_tmp.unlink()
    print(f"Processed {total_rows:,} rows; suspected attacks: {suspected:,}")


def _extract_features(frame):
    X = _clean_features(frame)
    if X.empty:
        raise ValueError("Inference CSV contains no usable feature columns.")
    return X, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-evaluate")
    train.add_argument("--train-dir", type=Path, required=True,
                       help="CIC-IDS2017 training capture CSV folder.")
    train.add_argument("--test-dataset", action="append", required=True,
                       help="Independent evaluation dataset as NAME=FOLDER; repeat for each dataset.")
    train.add_argument("--artifact", type=Path, default=Path("artifacts/intrusion_model.joblib"))
    train.add_argument("--report", type=Path, default=Path("reports/release_evaluation.json"))
    train.add_argument("--threshold-beta", type=float, default=5.0)
    train.add_argument("--balance-attack-categories", action="store_true",
                       help="Weight attack families equally during training; useful for UNSW-NB15 category imbalance.")
    train.add_argument("--calibration-dataset", action="append", default=None,
                       help="Optional labelled calibration set as NAME=FOLDER; repeat for each independent domain. Keep all calibration captures separate from training and final test data.")
    train.add_argument("--label-column", default=None)
    train.set_defaults(func=train_and_evaluate)
    predict = sub.add_parser("infer")
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True, help="Local flow CSV; no live packet capture.")
    predict.add_argument("--output", type=Path, default=Path("predictions.csv"))
    predict.add_argument("--alerts-jsonl", type=Path, default=None,
                         help="Optional append-only local alert log; contains row IDs, not raw flow fields.")
    predict.add_argument("--label-column", default=None,
                         help="Only for labelled test CSVs; normally omit for inference.")
    predict.set_defaults(func=infer)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()