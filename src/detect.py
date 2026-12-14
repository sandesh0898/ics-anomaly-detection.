"""Hybrid detector: physics/logic rules + PCA reconstruction error.

A row raises an alarm if ANY rule fires OR the PCA score crosses its threshold.

Usage (from the project folder):
    python -m src.detect
    python -m src.detect --raw data\\raw\\test_with_attacks.csv --features data\\processed\\test_features.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models import normalize_scores
from src.rules import evaluate_rules

DEFAULT_RAW = Path("data") / "raw" / "test_with_attacks.csv"
DEFAULT_FEATURES = Path("data") / "processed" / "test_features.csv"
OUTPUT_PATH = Path("reports") / "detections.csv"
NORMAL_NAMES = ["normal", "none", "", "nan"]


def load_pca():
    pca = joblib.load(config.PCA_PATH)
    thresholds = joblib.load(config.THRESHOLDS_PATH)
    return pca, thresholds


def pca_scores(pca, X):
    reconstructed = pca.inverse_transform(pca.transform(X))
    return np.mean((X - reconstructed) ** 2, axis=1)


def align(raw, features):
    """Make both tables the same length (rolling features can drop first rows)."""
    if len(raw) > len(features):
        raw = raw.iloc[len(raw) - len(features):]
    elif len(features) > len(raw):
        raise ValueError("Features file has more rows than the raw file.")
    return raw.reset_index(drop=True), features.reset_index(drop=True)


def detect(raw, features):
    pca, thresholds = load_pca()

    # Rules (run on the full raw data, then aligned)
    rule_results = evaluate_rules(raw.copy()).reset_index(drop=True)
    rule_names = [c for c in rule_results.columns if c != "rule_violations"]

    raw, features = align(raw, features)
    rule_results = rule_results.iloc[len(rule_results) - len(raw):]
    rule_results = rule_results.reset_index(drop=True)

    # PCA
    X = features[thresholds["feature_columns"]].fillna(0.0).to_numpy(dtype=float)
    pca_norm = normalize_scores(pca_scores(pca, X), thresholds["pca"])

    rule_flag = rule_results["rule_violations"].to_numpy() > 0
    pca_flag = pca_norm >= 0.5

    out = pd.DataFrame()
    if "timestamp" in raw.columns:
        out["timestamp"] = raw["timestamp"]
    out["rule_violations"] = rule_results["rule_violations"].to_numpy()
    out["rules_fired"] = rule_results[rule_names].apply(
        lambda row: ", ".join(name for name in rule_names if row[name] == 1),
        axis=1,
    )
    out["pca_score"] = np.round(pca_norm, 3)
    out["rule_alarm"] = rule_flag.astype(int)
    out["pca_alarm"] = pca_flag.astype(int)
    out["alarm"] = (rule_flag | pca_flag).astype(int)
    out["reason"] = np.select(
        [rule_flag & pca_flag, rule_flag, pca_flag],
        ["rules + pca", "rules", "pca"],
        default="",
    )
    for col in ["label", "attack_type"]:
        if col in raw.columns:
            out[col] = raw[col]
    return out


def report(out):
    total = len(out)
    alarms = int(out["alarm"].sum())
    print(f"\nRows checked: {total}   Alarms raised: {alarms}")
    print(out["reason"].replace("", np.nan).value_counts().to_string())

    if "label" not in out.columns:
        return

    is_attack = out["label"].astype(int).to_numpy() == 1
    attack_types = None
    if "attack_type" in out.columns:
        attack_types = out["attack_type"].fillna("normal").astype(str).str.lower()

    print("\nDetection rate per attack type:")
    print(f"  {'attack':<20} {'rules':>7} {'pca':>7} {'hybrid':>7}")
    if attack_types is not None:
        types = sorted(t for t in attack_types.unique() if t not in NORMAL_NAMES)
        for attack in types:
            mask = (attack_types == attack).to_numpy()
            print(
                f"  {attack:<20}"
                f" {out['rule_alarm'][mask].mean():>7.0%}"
                f" {out['pca_alarm'][mask].mean():>7.0%}"
                f" {out['alarm'][mask].mean():>7.0%}"
            )
    print(
        f"  {'ALL ATTACKS':<20}"
        f" {out['rule_alarm'][is_attack].mean():>7.0%}"
        f" {out['pca_alarm'][is_attack].mean():>7.0%}"
        f" {out['alarm'][is_attack].mean():>7.0%}"
    )

    print("\nFalse alarm rows among normal rows:")
    for col, name in [("rule_alarm", "rules"), ("pca_alarm", "pca"), ("alarm", "hybrid")]:
        fp = int(out[col][~is_attack].sum())
        print(f"  {name:<8} {fp}  ({fp / max(1, (~is_attack).sum()):.1%})")


def main():
    parser = argparse.ArgumentParser(description="Hybrid ICS anomaly detector")
    parser.add_argument("--raw", default=str(DEFAULT_RAW))
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    args = parser.parse_args()

    raw = pd.read_csv(args.raw)
    features = pd.read_csv(args.features)
    print(f"Raw data: {args.raw}  ({len(raw)} rows)")
    print(f"Features: {args.features}  ({len(features)} rows)")

    out = detect(raw, features)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(f"Saved detections to {output}")

    report(out)


if __name__ == "__main__":
    main()