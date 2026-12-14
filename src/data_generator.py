import numpy as np
import pandas as pd

from src import config


def build_attack_schedule(n_samples, rng):
    event_types = [
        config.ATTACK_TYPES[index % len(config.ATTACK_TYPES)]
        for index in range(config.ATTACK_EVENT_COUNT)
    ]
    event_types = [str(item) for item in rng.permutation(event_types)]

    schedule = []
    start = config.ATTACK_START_OFFSET
    low, high = config.ATTACK_DURATION_RANGE
    for attack_type in event_types:
        duration = int(rng.integers(low, high + 1))
        end = start + duration
        if end >= n_samples:
            break
        schedule.append({"type": attack_type, "start": start, "end": end})
        start = end + config.ATTACK_MIN_GAP + int(rng.integers(0, 100))
    return schedule


def simulate_plant(n_samples, rng, schedule):
    attack_lookup = {}
    for event in schedule:
        for step in range(event["start"], event["end"]):
            attack_lookup[step] = (event["type"], step - event["start"])

    level = config.LEVEL_INITIAL
    pump = 0
    valve = 0
    frozen_level = None
    rows = []

    for step in range(n_samples):
        attack_type, offset = attack_lookup.get(step, ("normal", 0))

        if level < config.PUMP_ON_BELOW:
            pump = 1
        elif level > config.PUMP_OFF_ABOVE:
            pump = 0

        if level > config.VALVE_OPEN_ABOVE:
            valve = 1
        elif level < config.VALVE_CLOSE_BELOW:
            valve = 0

        pump_command = 1 if attack_type == "command_injection" else pump

        inlet_true = config.PUMP_FLOW * pump_command
        outlet_true = config.VALVE_FLOW * valve + config.DEMAND_FLOW
        level = float(
            np.clip(
                level + config.LEVEL_GAIN * (inlet_true - outlet_true),
                config.LEVEL_BOUNDS[0],
                config.LEVEL_BOUNDS[1],
            )
        )

        measured_level = level + rng.normal(0, config.LEVEL_NOISE_STD)
        inlet_flow = inlet_true + rng.normal(0, config.FLOW_NOISE_STD)
        outlet_flow = outlet_true + rng.normal(0, config.FLOW_NOISE_STD)
        pressure = (
            config.PRESSURE_BASE
            + config.PRESSURE_PUMP_GAIN * pump_command
            + config.PRESSURE_LEVEL_GAIN * level
            + rng.normal(0, config.PRESSURE_NOISE_STD)
        )

        if attack_type == "sensor_spoofing":
            measured_level += config.SPOOF_LEVEL_OFFSET
        elif attack_type == "slow_drift":
            measured_level += config.DRIFT_RATE_PER_STEP * (offset + 1)

        if attack_type == "flatline":
            if frozen_level is None:
                frozen_level = measured_level
            measured_level = frozen_level
        else:
            frozen_level = None

        rows.append(
            {
                "level": measured_level,
                "inlet_flow": inlet_flow,
                "outlet_flow": outlet_flow,
                "pressure": pressure,
                "pump_state": pump_command,
                "valve_state": valve,
                config.LABEL_COLUMN: 0 if attack_type == "normal" else 1,
                config.ATTACK_TYPE_COLUMN: attack_type,
            }
        )

    return rows


def generate_dataset(n_samples, seed, include_attacks):
    rng = np.random.default_rng(seed)
    schedule = build_attack_schedule(n_samples, rng) if include_attacks else []
    rows = simulate_plant(n_samples, rng, schedule)

    data = pd.DataFrame(rows)
    data.insert(
        0,
        config.TIMESTAMP_COLUMN,
        pd.date_range(start="2026-01-01", periods=n_samples, freq="s"),
    )
    numeric_columns = config.SENSOR_COLUMNS
    data[numeric_columns] = data[numeric_columns].round(4)
    return data, schedule


def save_dataset(data, path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
    except OSError as error:
        raise RuntimeError(f"Could not save dataset to {path}: {error}") from error


def main():
    config.ensure_directories()

    train_data, _ = generate_dataset(
        config.TRAIN_SAMPLES, config.RANDOM_SEED, include_attacks=False
    )
    save_dataset(train_data, config.TRAIN_DATA_PATH)
    print(f"Training data: {len(train_data)} rows saved to {config.TRAIN_DATA_PATH}")

    test_data, schedule = generate_dataset(
        config.TEST_SAMPLES, config.RANDOM_SEED + 1, include_attacks=True
    )
    save_dataset(test_data, config.TEST_DATA_PATH)
    attack_rows = int(test_data[config.LABEL_COLUMN].sum())
    print(
        f"Test data: {len(test_data)} rows saved to {config.TEST_DATA_PATH} "
        f"({attack_rows} attack rows in {len(schedule)} events)"
    )
    for event in schedule:
        print(f"  {event['type']:<18} steps {event['start']} to {event['end']}")


if __name__ == "__main__":
    main()