# ICS Anomaly Detection

Hybrid intrusion detection for an industrial control system (ICS). The project simulates a water tank process and detects cyber attacks by combining **physics-based process rules** with **PCA anomaly detection**, then shows the results in a live **Streamlit** dashboard with audible alarms.

## Results

Evaluated on 5,000 test time steps containing 626 attack rows across four attack types.

| Attack type | Rules | PCA | **Hybrid** |
|---|---|---|---|
| Command injection | 69% | 17% | **71%** |
| Flatline | 92% | 90% | **92%** |
| Sensor spoofing | 73% | 100% | **100%** |
| Slow drift | 23% | 67% | **68%** |
| **All attacks** | 64% | 67% | **82%** |
| False alarms (normal rows) | 0.1% | 2.0% | **2.0%** |

**Key finding:** the two methods cover each other's blind spots. Rules catch command injection, which PCA mostly misses; PCA catches slow drift and spoofing, which the rules miss. Combined, the detector catches **82% of attacks** with no extra false alarms compared with PCA alone.

Isolation Forest was also tested as a baseline but detected only about 1% of attacks at a usable alarm threshold, so it is not part of the final detector.

## How it works

```
data_generator  ->  preprocessing  ->  rules  +  PCA model  ->  hybrid detector  ->  dashboard
 (simulated         (25 features:       (process   (trained on      (alarm if either     (Streamlit)
  tank data)         diffs, rolling      logic       normal data      method flags
                     stats, flow         checks)     only)            a row)
                     balance)
```

**The process:** a water tank with an inlet flow, an outlet flow, a pump, a valve, a level sensor and a pressure sensor.

**Attack types simulated:**

- **Command injection:** false ON/OFF commands sent to the pump or valve
- **Flatline:** a sensor gets stuck at one value
- **Sensor spoofing:** a sensor reports fake readings
- **Slow drift:** readings are pushed off gradually so no single step looks wrong

**Detection methods:**

- **Rules** (`src/rules.py`): checks such as the pump running while the tank is already full, the level changing in a way the flows cannot explain, or a sensor frozen for too long.
- **PCA** (`src/train.py`): learns what normal operation looks like. Attack data reconstructs poorly, and rows whose reconstruction error is above the 99.5th percentile of normal training data raise an alarm.
- **Hybrid** (`src/detect.py`): raises an alarm if either method flags a row.

## Dashboard

The Streamlit app (`app.py`) has a login page and four pages:

- **Home:** plant status, headline numbers, latest sensor readings and recent alarms
- **Monitor:** a live replay of the sensor stream that **beeps and marks each alarm on the graph**, plus a history view
- **Analysis:** rules vs PCA vs hybrid detection rate for each attack type
- **Alarms:** a searchable alarm log with CSV download

Demo login: `admin` / `admin123`

## Project structure

```
ics-anomaly-detection/
├── app.py                  Streamlit dashboard
├── src/
│   ├── config.py           Paths and settings
│   ├── data_generator.py   Simulated tank data with attacks
│   ├── preprocessing.py    Feature engineering
│   ├── rules.py            Process logic rules
│   ├── models.py           Model helpers and score thresholds
│   ├── train.py            Trains Isolation Forest and PCA on normal data
│   ├── evaluate.py         Compares the models on the test set
│   └── detect.py           Hybrid detector (rules + PCA)
├── data/
│   ├── raw/                train_normal.csv, test_with_attacks.csv
│   └── processed/          train_features.csv, test_features.csv
├── models/                 Saved models (.joblib)
├── reports/                detections.csv
└── tests/
```

## Getting started

```bash
git clone https://github.com/sandesh0898/ics-anomaly-detection..git
cd ics-anomaly-detection.
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

The data and trained models are included in the repository, so you can start the dashboard straight away:

```bash
streamlit run app.py
```

To rerun the full pipeline:

```bash
python -m src.rules       # rule detection rates
python -m src.train       # train the models
python -m src.evaluate    # compare Isolation Forest and PCA
python -m src.detect      # hybrid detector, writes reports/detections.csv
```

## Tech stack

Python, pandas, NumPy, scikit-learn, Altair, Streamlit

## Limitations

- The data is simulated, not from a real plant.
- Command injection is still the hardest attack for PCA. Most of its detection comes from the rules.
- The dashboard login is a demo and is not meant for production use.