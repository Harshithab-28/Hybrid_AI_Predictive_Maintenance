from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = Path(
    "data/raw/CMAPSSData/train_FD001.txt"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Dataset columns
# --------------------------------------------------

BASE_COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
]

SENSOR_COLUMNS = [
    f"sensor_{i}"
    for i in range(1, 22)
]


ALL_COLUMNS = BASE_COLUMNS + SENSOR_COLUMNS


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

def load_data():

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=ALL_COLUMNS
    )

    return df


# --------------------------------------------------
# Select useful sensors
# --------------------------------------------------

def select_sensors(df):

    # Remove sensors with <= 2 unique values.
    #
    # These sensors provide little or no
    # useful variation for degradation modeling.

    unique_counts = df[SENSOR_COLUMNS].nunique()

    selected_sensors = unique_counts[
        unique_counts > 2
    ].index.tolist()

    removed_sensors = unique_counts[
        unique_counts <= 2
    ].index.tolist()

    return selected_sensors, removed_sensors


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("FEATURE SELECTION - NASA CMAPSS FD001")
    print("=" * 70)

    df = load_data()

    selected_sensors, removed_sensors = select_sensors(df)

    print("\nRemoved sensors:")
    for sensor in removed_sensors:
        print(f"  - {sensor}")

    print("\nSelected sensors:")
    for sensor in selected_sensors:
        print(f"  - {sensor}")

    print(
        f"\nTotal sensors before selection: "
        f"{len(SENSOR_COLUMNS)}"
    )

    print(
        f"Total sensors after selection: "
        f"{len(selected_sensors)}"
    )

    # Save selected sensor list
    pd.DataFrame({
        "selected_sensor": selected_sensors
    }).to_csv(
        OUTPUT_DIR / "selected_sensors.csv",
        index=False
    )

    # Save removed sensor list
    pd.DataFrame({
        "removed_sensor": removed_sensors
    }).to_csv(
        OUTPUT_DIR / "removed_sensors.csv",
        index=False
    )

    print("\nSaved:")
    print("data/processed/selected_sensors.csv")
    print("data/processed/removed_sensors.csv")