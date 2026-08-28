from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = Path(
    "data/raw/CMAPSSData/train_FD001.txt"
)

SENSOR_PATH = Path(
    "data/processed/selected_sensors.csv"
)

OUTPUT_PATH = Path(
    "data/processed/train_with_rul.csv"
)

RUL_CAP = 125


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
# Load raw dataset
# --------------------------------------------------

def load_dataset():

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=ALL_COLUMNS,
        engine="python"
    )

    # Safety check
    if df.shape[1] != 26:
        raise ValueError(
            f"Expected 26 columns, got {df.shape[1]}"
        )

    return df


# --------------------------------------------------
# Load selected sensors
# --------------------------------------------------

def load_selected_sensors():

    sensors_df = pd.read_csv(
        SENSOR_PATH
    )

    return sensors_df[
        "selected_sensor"
    ].tolist()


# --------------------------------------------------
# Generate RUL
# --------------------------------------------------

def generate_rul(df):

    max_cycles = (
        df.groupby("unit_id")["cycle"]
        .max()
        .rename("max_cycle")
    )

    df = df.merge(
        max_cycles,
        on="unit_id",
        how="left"
    )

    df["RUL"] = (
        df["max_cycle"] - df["cycle"]
    )

    # Cap RUL at 125 cycles
    df["RUL"] = df["RUL"].clip(
        upper=RUL_CAP
    )

    df = df.drop(
        columns=["max_cycle"]
    )

    return df


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("RUL GENERATION - NASA CMAPSS FD001")
    print("=" * 70)

    # ----------------------------------------------
    # Load raw data
    # ----------------------------------------------

    df = load_dataset()

    print(
        f"\nRaw dataset shape: {df.shape}"
    )

    # ----------------------------------------------
    # Verify first row
    # ----------------------------------------------

    print("\nRaw first row after parsing:")

    print(
        df.iloc[0].to_string()
    )

    # ----------------------------------------------
    # Load selected sensors
    # ----------------------------------------------

    selected_sensors = load_selected_sensors()

    print(
        f"\nSelected sensors: "
        f"{len(selected_sensors)}"
    )

    # ----------------------------------------------
    # Generate RUL
    # ----------------------------------------------

    df = generate_rul(df)

    # ----------------------------------------------
    # Select final columns
    # ----------------------------------------------

    final_columns = (
        BASE_COLUMNS
        + selected_sensors
        + ["RUL"]
    )

    df = df[final_columns]

    # ----------------------------------------------
    # Save processed dataset
    # ----------------------------------------------

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nProcessed dataset shape: "
        f"{df.shape}"
    )

    # ----------------------------------------------
    # Display first rows
    # ----------------------------------------------

    print("\nFirst 5 rows:")

    print(
        df.head().to_string(
            index=False
        )
    )

    # ----------------------------------------------
    # RUL statistics
    # ----------------------------------------------

    print("\nRUL statistics:")

    print(
        df["RUL"].describe()
    )

    print(
        f"\nMaximum RUL: {df['RUL'].max()}"
    )

    print(
        f"Minimum RUL: {df['RUL'].min()}"
    )

    print(
        f"\nSaved to:\n{OUTPUT_PATH}"
    )

    print(
        "\nRUL generation completed successfully!"
    )