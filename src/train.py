"""Train the Isolation Forest and PCA models on normal data and save them."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.models import compute_reference, save_models

LABEL_COLUMNS = ["label", "is_attack", "attack", "attack_type", "anomaly"]
DROP_COLUMNS = LABEL_COLUMNS + ["timestamp", "time", "index"]


def find_training_csv():
    data_dir = Path("data")
    csvs = sorted(data_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            "No CSV files found in the data folder. Run the data generator first."
        )
    for path in csvs:
        if "train" in path.name.lower():
            return path
    return csvs[0]


def normal_rows(df):
    """Keep only normal rows, if the file has a label column."""
    for col in LABEL_COLUMNS:
        if col in df.columns:
            values = df[col]
            if values.dtype == object:
                cleaned = values.fillna("normal").str.lower()
                return df[cleaned.isin(["normal", "none", ""])]
            return df[values == 0]
    return df


def feature_matrix(df):
    to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    features = df.drop(columns=to_drop)
    features = features.select_dtypes(include=[np.number])
    return features.fillna(0.0)


def pca_errors(pca, X):
    reconstructed = pca.inverse_transform(pca.transform(X))
    return np.mean((X - reconstructed) ** 2, axis=1)


def main():
    path = find_training_csv()
    print(f"Training data: {path}")

    df = pd.read_csv(path)
    df = normal_rows(df)
    features = feature_matrix(df)
    feature_columns = list(features.columns)
    print(f"Normal rows: {len(features)}")
    print(f"Features: {feature_columns}")
    X = features.to_numpy(dtype=float)

    # Isolation Forest
    isolation_forest = IsolationForest(
        n_estimators=200, contamination="auto", random_state=42
    )
    isolation_forest.fit(X)
    if_scores = -isolation_forest.score_samples(X)  # higher = more anomalous

    # PCA (scaled), scored by reconstruction error
    n_features = X.shape[1]
    n_components = int(n_features * 0.6)
    n_components = min(n_components, n_features - 1)
    n_components = max(n_components, 1)
    pca = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n_components)),
    ])
    pca.fit(X)
    pca_scores = pca_errors(pca, X)

    thresholds = {
        "isolation_forest": compute_reference(if_scores),
        "pca": compute_reference(pca_scores),
        "feature_columns": feature_columns,
    }

    save_models(isolation_forest, pca, thresholds)
    print("Saved models:")
    print(f"  {config.ISOLATION_FOREST_PATH}")
    print(f"  {config.PCA_PATH}")
    print(f"  {config.THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()