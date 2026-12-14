"""Evaluate the trained Isolation Forest and PCA models on the test data."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models import normalize_scores

TYPE_COLUMNS = ["attack_type", "attack"]
BINARY_COLUMNS = ["label", "is_attack", "anomaly"]
NORMAL_NAMES = ["normal", "none", ""]


TEST_FEATURES = Path("data") / "processed" / "test_features.csv"
TEST_RAW = Path("data") / "raw" / "test_with_attacks.csv"


def load_test_data():
    """Features from processed/, labels from raw/, aligned row by row."""
    features = pd.read_csv(TEST_FEATURES)
    raw = pd.read_csv(TEST_RAW)
    print(f"Features: {TEST_FEATURES}  ({len(features)} rows)")
    print(f"Labels:   {TEST_RAW}  ({len(raw)} rows)")

    if len(raw) < len(features):
        raise ValueError("The raw test file has fewer rows than the features file.")
    if len(raw) > len(features):
        # Rolling-window features drop the first rows, so match from the end.
        dropped = len(raw) - len(features)
        print(f"Note: aligning by the last {len(features)} rows ({dropped} dropped).")
        raw = raw.iloc[dropped:]

    raw = raw.reset_index(drop=True)
    features = features.reset_index(drop=True)
    label_cols = [c for c in TYPE_COLUMNS + BINARY_COLUMNS if c in raw.columns]
    if not label_cols:
        raise ValueError(
            f"No label column found in {TEST_RAW}. Columns are: {list(raw.columns)}"
        )
    for col in label_cols:
        features[col] = raw[col]
    return features


def get_attack_types(df):
    """Return a Series of attack type names, 'normal' for normal rows."""
    for col in TYPE_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            return df[col].fillna("normal").astype(str).str.lower()
    return None


def get_is_attack(df, attack_types):
    for col in BINARY_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return df[col].astype(int) == 1
    if attack_types is not None:
        return ~attack_types.isin(NORMAL_NAMES)
    raise ValueError(
        "Could not find a label column in the test data. "
        f"Columns are: {list(df.columns)}"
    )


def load_saved_models():
    isolation_forest = joblib.load(config.ISOLATION_FOREST_PATH)
    pca = joblib.load(config.PCA_PATH)
    thresholds = joblib.load(config.THRESHOLDS_PATH)
    return isolation_forest, pca, thresholds


def pca_errors(pca, X):
    reconstructed = pca.inverse_transform(pca.transform(X))
    return np.mean((X - reconstructed) ** 2, axis=1)


def summarize(name, flagged, is_attack, attack_types):
    flagged = np.asarray(flagged, dtype=bool)
    is_attack = np.asarray(is_attack, dtype=bool)

    tp = int(np.sum(flagged & is_attack))
    fp = int(np.sum(flagged & ~is_attack))
    fn = int(np.sum(~flagged & is_attack))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    print(f"\n=== {name} ===")
    print(f"  Precision: {precision:.2f}   Recall: {recall:.2f}   F1: {f1:.2f}")
    print(f"  False alarm rows among normal test rows: {fp}")

    if attack_types is not None:
        print("  Detection rate per attack type:")
        types = sorted(t for t in attack_types.unique() if t not in NORMAL_NAMES)
        for attack in types:
            mask = (attack_types == attack).to_numpy()
            rate = flagged[mask].mean() if mask.any() else 0.0
            print(f"    {attack:<20} {rate:.0%}")


def threshold_sweep(name, train_scores, test_scores, is_attack):
    """Show recall and false alarms if the alarm level were set differently."""
    is_attack = np.asarray(is_attack, dtype=bool)
    print(f"\n--- {name}: threshold sweep (percentile of normal training scores) ---")
    print(f"  {'percentile':>10} {'recall':>8} {'false alarms':>13}")
    for p in [90, 95, 97.5, 99, 99.5]:
        threshold = np.percentile(train_scores, p)
        flagged = test_scores >= threshold
        recall = flagged[is_attack].mean() if is_attack.any() else 0.0
        false_alarms = int(np.sum(flagged & ~is_attack))
        print(f"  {p:>10} {recall:>8.0%} {false_alarms:>13}")


def main():
    df = load_test_data()

    isolation_forest, pca, thresholds = load_saved_models()
    feature_columns = thresholds["feature_columns"]
    X = df[feature_columns].fillna(0.0).to_numpy(dtype=float)

    attack_types = get_attack_types(df)
    is_attack = get_is_attack(df, attack_types)
    print(f"Rows: {len(df)}   Attack rows: {int(is_attack.sum())}")

    if_raw = -isolation_forest.score_samples(X)
    pca_raw = pca_errors(pca, X)

    # normalize_scores maps baseline -> 0 and threshold -> 0.5
    if_norm = normalize_scores(if_raw, thresholds["isolation_forest"])
    pca_norm = normalize_scores(pca_raw, thresholds["pca"])

    if_flag = if_norm >= 0.5
    pca_flag = pca_norm >= 0.5
    either_flag = if_flag | pca_flag

    summarize("Isolation Forest", if_flag, is_attack, attack_types)
    summarize("PCA reconstruction", pca_flag, is_attack, attack_types)
    summarize("Combined (either model)", either_flag, is_attack, attack_types)

    # How would each model do with a different alarm level?
    train_path = Path("data") / "processed" / "train_features.csv"
    if train_path.exists():
        train_X = pd.read_csv(train_path)[feature_columns]
        train_X = train_X.fillna(0.0).to_numpy(dtype=float)
        train_if = -isolation_forest.score_samples(train_X)
        train_pca = pca_errors(pca, train_X)
        threshold_sweep("Isolation Forest", train_if, if_raw, is_attack)
        threshold_sweep("PCA reconstruction", train_pca, pca_raw, is_attack)


if __name__ == "__main__":
    main()