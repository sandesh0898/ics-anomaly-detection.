import pandas as pd

from src import config
from src.preprocessing import build_features, load_dataset

CONTROL_MARGIN = 0.5
FROZEN_WINDOW = 3
FROZEN_STD_LIMIT = 1e-9

RULE_NAMES = [
    "level_out_of_bounds",
    "pressure_out_of_bounds",
    "level_jump",
    "level_flow_mismatch",
    "pump_flow_mismatch",
    "flow_valve_mismatch",
    "pump_logic_violation",
    "valve_logic_violation",
    "sensor_frozen",
]


def evaluate_rules(data):
    features = build_features(data)
    level = data["level"].astype(float)
    pressure = data["pressure"].astype(float)
    previous_level = level.shift(1)
    pump = data["pump_state"]
    valve = data["valve_state"]

    violations = pd.DataFrame(index=data.index)

    violations["level_out_of_bounds"] = (level < config.LEVEL_BOUNDS[0]) | (
        level > config.LEVEL_BOUNDS[1]
    )
    violations["pressure_out_of_bounds"] = (pressure < config.PRESSURE_BOUNDS[0]) | (
        pressure > config.PRESSURE_BOUNDS[1]
    )
    violations["level_jump"] = features["level_diff"].abs() > config.MAX_LEVEL_STEP
    violations["level_flow_mismatch"] = (
        features["level_diff_vs_flow"].abs() > config.LEVEL_TREND_TOLERANCE
    )
    violations["pump_flow_mismatch"] = (
        data["inlet_flow"] - config.PUMP_FLOW * pump
    ).abs() > config.FLOW_PUMP_TOLERANCE
    violations["flow_valve_mismatch"] = (
        data["outlet_flow"] - (config.VALVE_FLOW * valve + config.DEMAND_FLOW)
    ).abs() > config.FLOW_PUMP_TOLERANCE
    violations["pump_logic_violation"] = (
        (pump == 1) & (previous_level > config.PUMP_OFF_ABOVE + CONTROL_MARGIN)
    ) | ((pump == 0) & (previous_level < config.PUMP_ON_BELOW - CONTROL_MARGIN))
    violations["valve_logic_violation"] = (
        (valve == 1) & (previous_level < config.VALVE_CLOSE_BELOW - CONTROL_MARGIN)
    ) | ((valve == 0) & (previous_level > config.VALVE_OPEN_ABOVE + CONTROL_MARGIN))
    violations["sensor_frozen"] = (
        level.rolling(window=FROZEN_WINDOW).std() < FROZEN_STD_LIMIT
    )

    results = violations[RULE_NAMES].astype(int)
    results["rule_violations"] = results[RULE_NAMES].sum(axis=1)
    results["rule_score"] = (results["rule_violations"] > 0).astype(float)
    return results


def summarize(title, data, results):
    flagged = results["rule_score"] > 0
    print(f"\n{title}: {int(flagged.sum())} of {len(data)} rows flagged")
    for rule in RULE_NAMES:
        print(f"  {rule:<24} {int(results[rule].sum())}")


def main():
    train_data = load_dataset(config.TRAIN_DATA_PATH)
    test_data = load_dataset(config.TEST_DATA_PATH)

    train_results = evaluate_rules(train_data)
    test_results = evaluate_rules(test_data)

    summarize("Normal training data", train_data, train_results)
    summarize("Test data", test_data, test_results)

    flagged = test_results["rule_score"] > 0
    is_attack = test_data[config.LABEL_COLUMN] == 1
    print("\nRule detection rate per attack type (share of attack rows flagged):")
    for attack_type, group in test_data[is_attack].groupby(config.ATTACK_TYPE_COLUMN):
        rate = flagged.loc[group.index].mean()
        print(f"  {attack_type:<20} {rate:.0%}")
    print(f"\nFalse alarm rows among normal test rows: {int(flagged[~is_attack].sum())}")


if __name__ == "__main__":
    main()