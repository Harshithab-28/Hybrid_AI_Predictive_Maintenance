from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/train_with_rul.csv"
)

OUTPUT_DIR = Path(
    "data/processed"
)

SCALER_PATH = Path(
    "models/sensor_scaler.pkl"
)

RANDOM_SEED = 42

TRAIN_RATIO = 0.80


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_data():

    return pd.read_csv(INPUT_PATH)


# --------------------------------------------------
# Split by engine
# --------------------------------------------------

def split_by_engine(df):

    engine_ids = sorted(
        df["unit_id"].unique()
    )

    split_index = int(
        len(engine_ids) * TRAIN_RATIO
    )

    train_engines = engine_ids[
        :split_index
    ]

    validation_engines = engine_ids[
        split_index:
    ]

    train_df = df[
        df["unit_id"].isin(train_engines)
    ].copy()

    validation_df = df[
        df["unit_id"].isin(validation_engines)
    ].copy()

    return (
        train_df,
        validation_df,
        train_engines,
        validation_engines
    )


# --------------------------------------------------
# Normalize sensors
# --------------------------------------------------

def normalize_data(
    train_df,
    validation_df,
    sensor_columns
):

    scaler = MinMaxScaler()

    train_df[sensor_columns] = (
        scaler.fit_transform(
            train_df[sensor_columns]
        )
    )

    validation_df[sensor_columns] = (
        scaler.transform(
            validation_df[sensor_columns]
        )
    )

    return (
        train_df,
        validation_df,
        scaler
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("DATA NORMALIZATION - NASA CMAPSS FD001")
    print("=" * 70)

    df = load_data()

    print(
        f"\nTotal rows: {len(df)}"
    )

    print(
        f"Total engines: "
        f"{df['unit_id'].nunique()}"
    )

    # ------------------------------------------------
    # Sensor columns
    # ------------------------------------------------

    sensor_columns = [
        column
        for column in df.columns
        if column.startswith("sensor_")
    ]

    print(
        f"\nNumber of sensors: "
        f"{len(sensor_columns)}"
    )

    print("\nSensors:")
    print(sensor_columns)

    # ------------------------------------------------
    # Engine-based split
    # ------------------------------------------------

    (
        train_df,
        validation_df,
        train_engines,
        validation_engines
    ) = split_by_engine(df)

    print(
        f"\nTraining engines: "
        f"{len(train_engines)}"
    )

    print(
        f"Validation engines: "
        f"{len(validation_engines)}"
    )

    print(
        f"Training rows: "
        f"{len(train_df)}"
    )

    print(
        f"Validation rows: "
        f"{len(validation_df)}"
    )

    # ------------------------------------------------
    # Normalize
    # ------------------------------------------------

    (
        train_df,
        validation_df,
        scaler
    ) = normalize_data(
        train_df,
        validation_df,
        sensor_columns
    )

    # ------------------------------------------------
    # Save scaler
    # ------------------------------------------------

    SCALER_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    # ------------------------------------------------
    # Save datasets
    # ------------------------------------------------

    train_path = (
        OUTPUT_DIR /
        "train_normalized.csv"
    )

    validation_path = (
        OUTPUT_DIR /
        "validation_normalized.csv"
    )

    train_df.to_csv(
        train_path,
        index=False
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    # ------------------------------------------------
    # Verification
    # ------------------------------------------------

    print("\nNormalized training sensor ranges:")

    print(
        train_df[sensor_columns]
        .describe()
        .loc[["min", "max"]]
        .T
    )

    print("\nSaved files:")

    print(train_path)
    print(validation_path)
    print(SCALER_PATH)

    print(
        "\nNormalization completed successfully!"
    )