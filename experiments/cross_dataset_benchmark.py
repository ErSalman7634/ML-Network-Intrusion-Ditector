"""Compare intrusion models on CIC-IDS2017 and test transfer to CIC-IDS2018.

Model selection and threshold calibration use only CIC-IDS2017 training captures.
The CIC-IDS2017 Friday capture and CIC-IDS2018 file are untouched test sets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ML_Network_Intrusion_Detector import _clean_capture

RANDOM_STATE = 42
DEFAULT_MAX_ROWS = 100_000


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).strip().casefold()).strip()


# CICFlowMeter header aliases used by the 2017 and 2018 releases.
_FEATURE_GROUPS = {
    "dst_port": ["Destination Port", "Dst Port"],
    "protocol": ["Protocol"],
    "flow_duration": ["Flow Duration"],
    "tot_fwd_pkts": ["Total Fwd Packets", "Tot Fwd Pkts"],
    "tot_bwd_pkts": ["Total Backward Packets", "Tot Bwd Pkts"],
    "totlen_fwd_pkts": ["Total Length of Fwd Packets", "TotLen Fwd Pkts"],
    "totlen_bwd_pkts": ["Total Length of Bwd Packets", "TotLen Bwd Pkts"],
    "fwd_pkt_len_max": ["Fwd Packet Length Max", "Fwd Pkt Len Max"],
    "fwd_pkt_len_min": ["Fwd Packet Length Min", "Fwd Pkt Len Min"],
    "fwd_pkt_len_mean": ["Fwd Packet Length Mean", "Fwd Pkt Len Mean"],
    "fwd_pkt_len_std": ["Fwd Packet Length Std", "Fwd Pkt Len Std"],
    "bwd_pkt_len_max": ["Bwd Packet Length Max", "Bwd Pkt Len Max"],
    "bwd_pkt_len_min": ["Bwd Packet Length Min", "Bwd Pkt Len Min"],
    "bwd_pkt_len_mean": ["Bwd Packet Length Mean", "Bwd Pkt Len Mean"],
    "bwd_pkt_len_std": ["Bwd Packet Length Std", "Bwd Pkt Len Std"],
    "flow_byts_s": ["Flow Bytes/s", "Flow Byts/s"],
    "flow_pkts_s": ["Flow Packets/s", "Flow Pkts/s"],
    "flow_iat_mean": ["Flow IAT Mean"],
    "flow_iat_std": ["Flow IAT Std"],
    "flow_iat_max": ["Flow IAT Max"],
    "flow_iat_min": ["Flow IAT Min"],
    "fwd_iat_tot": ["Fwd IAT Total", "Fwd IAT Tot"],
    "fwd_iat_mean": ["Fwd IAT Mean"],
    "fwd_iat_std": ["Fwd IAT Std"],
    "fwd_iat_max": ["Fwd IAT Max"],
    "fwd_iat_min": ["Fwd IAT Min"],
    "bwd_iat_tot": ["Bwd IAT Total", "Bwd IAT Tot"],
    "bwd_iat_mean": ["Bwd IAT Mean"],
    "bwd_iat_std": ["Bwd IAT Std"],
    "bwd_iat_max": ["Bwd IAT Max"],
    "bwd_iat_min": ["Bwd IAT Min"],
    "fwd_psh_flags": ["Fwd PSH Flags"],
    "bwd_psh_flags": ["Bwd PSH Flags"],
    "fwd_urg_flags": ["Fwd URG Flags"],
    "bwd_urg_flags": ["Bwd URG Flags"],
    "fwd_header_len": ["Fwd Header Length", "Fwd Header Len"],
    "bwd_header_len": ["Bwd Header Length", "Bwd Header Len"],
    "fwd_pkts_s": ["Fwd Packets/s", "Fwd Pkts/s"],
    "bwd_pkts_s": ["Bwd Packets/s", "Bwd Pkts/s"],
    "pkt_len_min": ["Min Packet Length", "Pkt Len Min"],
    "pkt_len_max": ["Max Packet Length", "Pkt Len Max"],
    "pkt_len_mean": ["Packet Length Mean", "Pkt Len Mean"],
    "pkt_len_std": ["Packet Length Std", "Pkt Len Std"],
    "pkt_len_var": ["Packet Length Variance", "Pkt Len Var"],
    "fin_flag_cnt": ["FIN Flag Count", "FIN Flag Cnt"],
    "syn_flag_cnt": ["SYN Flag Count", "SYN Flag Cnt"],
    "rst_flag_cnt": ["RST Flag Count", "RST Flag Cnt"],
    "psh_flag_cnt": ["PSH Flag Count", "PSH Flag Cnt"],
    "ack_flag_cnt": ["ACK Flag Count", "ACK Flag Cnt"],
    "urg_flag_cnt": ["URG Flag Count", "URG Flag Cnt"],
    "cwe_flag_count": ["CWE Flag Count"],
    "ece_flag_cnt": ["ECE Flag Count", "ECE Flag Cnt"],
    "down_up_ratio": ["Down/Up Ratio"],
    "pkt_size_avg": ["Average Packet Size", "Pkt Size Avg"],
    "fwd_seg_size_avg": ["Avg Fwd Segment Size", "Fwd Seg Size Avg"],
    "bwd_seg_size_avg": ["Avg Bwd Segment Size", "Bwd Seg Size Avg"],
    "fwd_byts_b_avg": ["Fwd Avg Bytes/Bulk", "Fwd Byts/b Avg"],
    "fwd_pkts_b_avg": ["Fwd Avg Packets/Bulk", "Fwd Pkts/b Avg"],
    "fwd_blk_rate_avg": ["Fwd Avg Bulk Rate", "Fwd Blk Rate Avg"],
    "bwd_byts_b_avg": ["Bwd Avg Bytes/Bulk", "Bwd Byts/b Avg"],
    "bwd_pkts_b_avg": ["Bwd Avg Packets/Bulk", "Bwd Pkts/b Avg"],
    "bwd_blk_rate_avg": ["Bwd Avg Bulk Rate", "Bwd Blk Rate Avg"],
    "subflow_fwd_pkts": ["Subflow Fwd Packets", "Subflow Fwd Pkts"],
    "subflow_fwd_byts": ["Subflow Fwd Bytes", "Subflow Fwd Byts"],
    "subflow_bwd_pkts": ["Subflow Bwd Packets", "Subflow Bwd Pkts"],
    "subflow_bwd_byts": ["Subflow Bwd Bytes", "Subflow Bwd Byts"],
    "init_fwd_win_byts": ["Init_Win_bytes_forward", "Init Fwd Win Byts"],
    "init_bwd_win_byts": ["Init_Win_bytes_backward", "Init Bwd Win Byts"],
    "fwd_act_data_pkts": ["act_data_pkt_fwd", "Fwd Act Data Pkts"],
    "fwd_seg_size_min": ["min_seg_size_forward", "Fwd Seg Size Min"],
    "active_mean": ["Active Mean"],
    "active_std": ["Active Std"],
    "active_max": ["Active Max"],
    "active_min": ["Active Min"],
    "idle_mean": ["Idle Mean"],
    "idle_std": ["Idle Std"],
    "idle_max": ["Idle Max"],
    "idle_min": ["Idle Min"],
}
_ALIAS_TO_CANONICAL = {
    _key(alias): canonical
    for canonical, aliases in _FEATURE_GROUPS.items()
    for alias in [canonical, *aliases]
}


def canonicalize_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize CICFlowMeter header variants and keep one copy of each feature."""
    result = frame.copy()
    result.columns = [_ALIAS_TO_CANONICAL.get(_key(c), _key(c).replace(" ", "_")) for c in result.columns]
    result = result.loc[:, ~result.columns.duplicated()]
    return result


def load_capture(path: Path, max_rows: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = pd.read_csv(path, low_memory=False, encoding_errors="replace")
    label_column = next((c for c in raw.columns if str(c).strip().casefold() == "label"), None)
    if label_column is None:
        raise ValueError(f"{path} has no Label column")
    labels = raw[label_column].astype("string").str.strip()
    X, y = _clean_capture(raw)
    labels = labels.loc[y.index]
    if len(X) > max_rows:
        selected = X.sample(max_rows, random_state=RANDOM_STATE).index
        X, y, labels = X.loc[selected], y.loc[selected], labels.loc[selected]
    X = canonicalize_features(X).reset_index(drop=True)
    return X, y.reset_index(drop=True), labels.reset_index(drop=True)


def load_many(paths: list[Path], max_rows: int):
    frames, targets, families = [], [], []
    for path in paths:
        X, y, labels = load_capture(path, max_rows)
        print(f"{path.name}: sampled {len(X):,} rows; attacks={(y == 1).sum():,}; benign={(y == 0).sum():,}")
        frames.append(X)
        targets.append(y)
        families.append(labels)
    return (
        pd.concat(frames, ignore_index=True, sort=False),
        pd.concat(targets, ignore_index=True),
        pd.concat(families, ignore_index=True),
    )


def select_threshold(y_true: pd.Series, scores: np.ndarray, min_precision: float):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    eligible = np.flatnonzero(precision[:-1] >= min_precision)
    if not len(eligible):
        raise ValueError(
            f"No validation threshold achieved the required precision floor of {min_precision:.3f}. "
            "Do not silently lower the floor; inspect data quality and model features."
        )
    best = max(eligible, key=lambda i: (recall[i], precision[i], -thresholds[i]))
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def _candidate_models():
    return {
        "random_forest_balanced": (
            RandomForestClassifier(
                n_estimators=160, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "extra_trees_balanced": (
            ExtraTreesClassifier(
                n_estimators=180, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced", random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "hist_gradient_boosting_weighted": (
            HistGradientBoostingClassifier(
                max_iter=160, learning_rate=0.08, max_leaf_nodes=31,
                l2_regularization=1.0, random_state=RANDOM_STATE,
            ),
            True,
        ),
    }


def fit_candidate(name: str, X: pd.DataFrame, y: pd.Series):
    model, use_sample_weights = _candidate_models()[name]
    imputer = SimpleImputer(strategy="median")
    transformed = imputer.fit_transform(X)
    if use_sample_weights:
        weights = compute_sample_weight(class_weight="balanced", y=y)
        model.fit(transformed, y, sample_weight=weights)
    else:
        model.fit(transformed, y)
    return imputer, model


def score_model(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if y_true.nunique() == 2 else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_positives_per_million_benign": float(fp * 1_000_000 / (fp + tn)) if fp + tn else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "benign_rows": int(tn + fp),
        "attack_rows": int(fn + tp),
        "missed_attacks": int(fn),
        "false_alarms": int(fp),
    }


def run_experiment(
    train_paths: list[Path],
    cic2017_test_path: Path,
    cic2018_test_path: Path,
    max_rows: int = DEFAULT_MAX_ROWS,
    min_precision: float = 0.90,
) -> dict:
    X_train_raw, y_train, _ = load_many(train_paths, max_rows)
    X_2017_raw, y_2017, labels_2017 = load_capture(cic2017_test_path, max_rows)
    X_2018_raw, y_2018, labels_2018 = load_capture(cic2018_test_path, max_rows)

    common = sorted(set(X_train_raw.columns) & set(X_2017_raw.columns) & set(X_2018_raw.columns))
    if len(common) < 20:
        raise ValueError(
            f"Only {len(common)} common numeric features across CIC-IDS2017/2018; "
            "refusing an invalid cross-dataset comparison."
        )
    X_train = X_train_raw.reindex(columns=common)
    X_2017 = X_2017_raw.reindex(columns=common)
    X_2018 = X_2018_raw.reindex(columns=common)

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train
    )
    candidate_results = []
    eligible_candidates = []
    for name in _candidate_models():
        imputer, model = fit_candidate(name, X_fit, y_fit)
        validation_scores = model.predict_proba(imputer.transform(X_valid))[:, 1]
        try:
            threshold, val_precision, val_recall = select_threshold(
                y_valid, validation_scores, min_precision
            )
            row = {
                "model": name,
                "validation_threshold": threshold,
                "validation_precision_at_threshold": val_precision,
                "validation_recall_at_threshold": val_recall,
                "validation_average_precision": float(average_precision_score(y_valid, validation_scores)),
                "eligible": True,
            }
            eligible_candidates.append(row)
        except ValueError as exc:
            row = {"model": name, "eligible": False, "reason": str(exc)}
        candidate_results.append(row)

    if not eligible_candidates:
        raise RuntimeError(
            f"No candidate met the validation precision floor {min_precision:.3f}; "
            "no model will be promoted."
        )
    selected = max(
        eligible_candidates,
        key=lambda r: (
            r["validation_recall_at_threshold"],
            r["validation_precision_at_threshold"],
            r["validation_average_precision"],
        ),
    )
    selected_name = selected["model"]
    threshold = selected["validation_threshold"]

    # Final refit uses all CIC-IDS2017 training captures. Test captures remain untouched.
    final_imputer, final_model = fit_candidate(selected_name, X_train, y_train)
    score_2017 = final_model.predict_proba(final_imputer.transform(X_2017))[:, 1]
    score_2018 = final_model.predict_proba(final_imputer.transform(X_2018))[:, 1]

    result = {
        "selected_model": selected_name,
        "decision_threshold": threshold,
        "minimum_validation_precision": min_precision,
        "selected_validation_precision": selected["validation_precision_at_threshold"],
        "selected_validation_recall": selected["validation_recall_at_threshold"],
        "validation_average_precision": selected["validation_average_precision"],
        "common_feature_count": len(common),
        "common_features": common,
        "training_rows": len(X_train),
        "cic2017_holdout_file": cic2017_test_path.name,
        "cic2018_holdout_file": cic2018_test_path.name,
        "candidates": candidate_results,
        "cic2017_same_dataset_holdout": score_model(y_2017, score_2017, threshold),
        "cic2018_cross_dataset_holdout": score_model(y_2018, score_2018, threshold),
        "cic2017_attack_families": labels_2017[y_2017 == 1].value_counts().to_dict(),
        "cic2018_attack_families": labels_2018[y_2018 == 1].value_counts().to_dict(),
        "interpretation": (
            "Threshold and model selection used only an internal validation split of CIC-IDS2017 training captures. "
            "The CIC-IDS2017 holdout and the separate CIC-IDS2018 dataset were not used for model or threshold selection. "
            "A cross-dataset performance drop indicates domain shift and is a release blocker, not something to hide by retuning on the test set."
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cic2017-dir", type=Path, required=True)
    parser.add_argument("--cic2017-holdout", type=str, required=True)
    parser.add_argument("--cic2018-csv", type=Path, required=True)
    parser.add_argument("--max-rows-per-file", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--minimum-precision", type=float, default=0.90)
    parser.add_argument("--output", type=Path, default=Path("cross-dataset-results.json"))
    args = parser.parse_args()
    if args.max_rows_per_file < 100 or not 0.5 < args.minimum_precision < 1:
        parser.error("max-rows-per-file must be >=100 and minimum-precision must be between 0.5 and 1")
    train_paths = [
        path for path in sorted(args.cic2017_dir.glob("*.csv"))
        if path.name != args.cic2017_holdout
    ]
    if len(train_paths) < 2:
        parser.error("Provide at least two CIC-IDS2017 training capture CSVs plus one separate holdout file.")
    holdout = args.cic2017_dir / args.cic2017_holdout
    if not holdout.is_file() or not args.cic2018_csv.is_file():
        parser.error("The CIC-IDS2017 holdout and CIC-IDS2018 test CSV must both exist.")
    result = run_experiment(
        train_paths, holdout, args.cic2018_csv,
        max_rows=args.max_rows_per_file,
        min_precision=args.minimum_precision,
    )
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
