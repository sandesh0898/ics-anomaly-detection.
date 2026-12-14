from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

TRAIN_DATA_PATH = DATA_RAW_DIR / "train_normal.csv"
TEST_DATA_PATH = DATA_RAW_DIR / "test_with_attacks.csv"
PROCESSED_TRAIN_PATH = DATA_PROCESSED_DIR / "train_features.csv"
PROCESSED_TEST_PATH = DATA_PROCESSED_DIR / "test_features.csv"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
ISOLATION_FOREST_PATH = MODELS_DIR / "isolation_forest.joblib"
PCA_PATH = MODELS_DIR / "pca.joblib"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.joblib"
RESULTS_PATH = REPORTS_DIR / "detection_results.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"

RANDOM_SEED = 42
TRAIN_SAMPLES = 10000
TEST_SAMPLES = 5000

TIMESTAMP_COLUMN = "timestamp"
LABEL_COLUMN = "label"
ATTACK_TYPE_COLUMN = "attack_type"
SENSOR_COLUMNS = ["level", "inlet_flow", "outlet_flow", "pressure"]
ACTUATOR_COLUMNS = ["pump_state", "valve_state"]
BASE_COLUMNS = SENSOR_COLUMNS + ACTUATOR_COLUMNS

LEVEL_INITIAL = 50.0
PUMP_ON_BELOW = 40.0
PUMP_OFF_ABOVE = 70.0
VALVE_OPEN_ABOVE = 60.0
VALVE_CLOSE_BELOW = 50.0
PUMP_FLOW = 3.0
VALVE_FLOW = 1.6
DEMAND_FLOW = 0.4
LEVEL_GAIN = 0.5
PRESSURE_BASE = 2.0
PRESSURE_PUMP_GAIN = 1.5
PRESSURE_LEVEL_GAIN = 0.02
LEVEL_NOISE_STD = 0.05
FLOW_NOISE_STD = 0.05
PRESSURE_NOISE_STD = 0.03

ATTACK_TYPES = ["sensor_spoofing", "command_injection", "slow_drift", "flatline"]
ATTACK_EVENT_COUNT = 8
ATTACK_DURATION_RANGE = (40, 120)
ATTACK_MIN_GAP = 150
ATTACK_START_OFFSET = 200
SPOOF_LEVEL_OFFSET = 25.0
DRIFT_RATE_PER_STEP = 0.15

LEVEL_BOUNDS = (0.0, 100.0)
PRESSURE_BOUNDS = (0.5, 6.0)
MAX_LEVEL_STEP = 2.0
FLOW_PUMP_TOLERANCE = 0.8
LEVEL_TREND_TOLERANCE = 0.6

WINDOW_SIZE = 10

ISOLATION_FOREST_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.01,
    "random_state": RANDOM_SEED,
}
PCA_VARIANCE_RATIO = 0.95
THRESHOLD_PERCENTILE = 99.5

SCORE_WEIGHTS = {"rules": 0.4, "isolation_forest": 0.3, "pca": 0.3}
ALERT_THRESHOLD = 0.5
ALERT_SMOOTHING_WINDOW = 3
DETECTION_TOLERANCE_STEPS = 10


def ensure_directories():
    for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)