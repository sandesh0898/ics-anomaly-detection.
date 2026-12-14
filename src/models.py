import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src import config


def train_isolation_forest(scaled_features):
    model = IsolationForest(**config.ISOLATION_FOREST_PARAMS)
    model.fit(scaled_features)
    return model


def train_pca(scaled_features):
    model = PCA(
        n_components=config.PCA_VARIANCE_RATIO,
        svd_solver="full",
        random_state=config.RANDOM_SEED,
    )
    model.fit(scaled_features)
    return model


def isolation_forest_scores(model, scaled_features):
    return -model.score_samples(scaled_features)


def pca_reconstruction_error(model, scaled_features):
    values = np.asarray(scaled_features, dtype=float)
    reconstructed = model.inverse_transform(model.transform(values))
    return np.mean((values - reconstructed) ** 2, axis=1)


def compute_reference(train_scores):
    baseline = float(np.median(train_scores))
    threshold = float(np.percentile(train_scores, config.THRESHOLD_PERCENTILE))
    if threshold <= baseline:
        threshold = baseline + 1e-6
    return {"baseline": baseline, "threshold": threshold}


def normalize_scores(scores, reference):
    spread = reference["threshold"] - reference["baseline"]
    scaled = 0.5 * (np.asarray(scores, dtype=float) - reference["baseline"]) / spread
    return np.clip(scaled, 0.0, 1.0)


def save_models(isolation_forest, pca, thresholds):
    config.ensure_directories()
    joblib.dump(isolation_forest, config.ISOLATION_FOREST_PATH)
    joblib.dump(pca, config.PCA_PATH)
    joblib.dump(thresholds, config.THRESHOLDS_PATH)


def load_models():
    required = [config.ISOLATION_FOREST_PATH, config.PCA_PATH, config.THRESHOLDS_PATH]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}. Run 'python -m src.train' first."
            )
    return (
        joblib.load(config.ISOLATION_FOREST_PATH),
        joblib.load(config.PCA_PATH),
        joblib.load(config.THRESHOLDS_PATH),
    )