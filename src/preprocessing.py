import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run 'python -m src.data_generator' first."
        )
    try:
        data = pd.read_csv(path, parse_dates=[config.TIMESTAMP_COLUMN])
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read dataset {path}: {error}") from error

    missing = [column for column in config.BASE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return data


def build_features(data):
    features = pd.DataFrame(index=data.index)
    window = config.WINDOW_SIZE

    for column in config.BASE_COLUMNS:
        features[column] = data[column].astype(float)

    for column in config.SENSOR_COLUMNS:
        series = data[column].astype(float)
        features[f"{column}_diff"] = series.diff().fillna(0.0)
        rolling = series.rolling(window=window, min_periods=1)
        features[f"{column}_roll_mean"] = rolling.mean()
        features[f"{column}_roll_std"] = rolling.std().fillna(0.0)
        features[f"{column}_roll_range"] = rolling.max() - rolling.min()

    features["flow_balance"] = data["inlet_flow"] - data["outlet_flow"]
    features["flow_balance_roll_mean"] = (
        features["flow_balance"].rolling(window=window, min_periods=1).mean()
    )
    features["level_diff_vs_flow"] = (
        features["level_diff"] - config.LEVEL_GAIN * features["flow_balance"]
    )

    return features


def fit_scaler(features):
    scaler = StandardScaler()
    scaler.fit(features)
    return scaler


def apply_scaler(scaler, features):
    scaled = scaler.transform(features)
    return pd.DataFrame(scaled, columns=features.columns, index=features.index)


def save_scaler(scaler):
    config.ensure_directories()
    joblib.dump(scaler, config.SCALER_PATH)


def load_scaler():
    if not config.SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found at {config.SCALER_PATH}. Run 'python -m src.train' first."
        )
    return joblib.load(config.SCALER_PATH)


def main():
    config.ensure_directories()

    train_data = load_dataset(config.TRAIN_DATA_PATH)
    test_data = load_dataset(config.TEST_DATA_PATH)

    train_features = build_features(train_data)
    test_features = build_features(test_data)

    train_features.to_csv(config.PROCESSED_TRAIN_PATH, index=False)
    test_features.to_csv(config.PROCESSED_TEST_PATH, index=False)

    print(f"Train features: {train_features.shape[0]} rows, {train_features.shape[1]} columns")
    print(f"Test features:  {test_features.shape[0]} rows, {test_features.shape[1]} columns")
    print(f"Saved to {config.DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    main()