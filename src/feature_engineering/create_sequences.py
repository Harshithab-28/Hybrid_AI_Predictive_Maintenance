import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ============================================================
# IEEE PHM 2012 SEQUENCE GENERATION
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 SEQUENCE GENERATION")
print("=" * 70)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "ieee_features.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "sequences"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE = 30

TRAIN_BEARINGS = [
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2"
]

VALIDATION_BEARINGS = [
    "Bearing3_1",
    "Bearing3_2"
]

# ============================================================
# LOAD DATA
# ============================================================

print("\nInput:")
print(INPUT_FILE)

print("\nWindow size:")
print(WINDOW_SIZE)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"\nERROR: Feature file not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nDataset shape:")
print(df.shape)

# ============================================================
# FEATURE COLUMNS
# ============================================================

FEATURE_COLUMNS = [
    "x_mean",
    "x_std",
    "x_rms",
    "x_min",
    "x_max",
    "x_peak_to_peak",
    "x_abs_mean",
    "x_crest_factor",
    "x_skewness",
    "x_kurtosis",

    "y_mean",
    "y_std",
    "y_rms",
    "y_min",
    "y_max",
    "y_peak_to_peak",
    "y_abs_mean",
    "y_crest_factor",
    "y_skewness",
    "y_kurtosis"
]

TARGET_COLUMN = "RUL"

# Check columns
missing_features = [
    col for col in FEATURE_COLUMNS
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"\nERROR: Missing feature columns:\n{missing_features}"
    )

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        "\nERROR: RUL column not found."
    )

# ============================================================
# CHECK BEARINGS
# ============================================================

print("\nAvailable bearings:")

for bearing in df["bearing"].unique():

    count = len(df[df["bearing"] == bearing])

    print(f"{bearing}: {count} rows")

# ============================================================
# SPLIT DATA BY BEARING
# ============================================================

train_df = df[
    df["bearing"].isin(TRAIN_BEARINGS)
].copy()

validation_df = df[
    df["bearing"].isin(VALIDATION_BEARINGS)
].copy()

print("\nTraining rows:")
print(len(train_df))

print("\nValidation rows:")
print(len(validation_df))

# ============================================================
# SORT DATA
# ============================================================

train_df = train_df.sort_values(
    ["bearing", "measurement"]
).reset_index(drop=True)

validation_df = validation_df.sort_values(
    ["bearing", "measurement"]
).reset_index(drop=True)

# ============================================================
# FEATURE NORMALIZATION
#
# IMPORTANT:
# Fit scaler ONLY on training data.
# Then use the same scaler for validation data.
# ============================================================

print("\n" + "=" * 70)
print("FEATURE NORMALIZATION")
print("=" * 70)

scaler = StandardScaler()

train_df[FEATURE_COLUMNS] = scaler.fit_transform(
    train_df[FEATURE_COLUMNS]
)

validation_df[FEATURE_COLUMNS] = scaler.transform(
    validation_df[FEATURE_COLUMNS]
)

print("\nTraining feature range after normalization:")

print(
    "min =",
    train_df[FEATURE_COLUMNS].min().min()
)

print(
    "max =",
    train_df[FEATURE_COLUMNS].max().max()
)

# ============================================================
# SAVE SCALER
# ============================================================

import joblib

SCALER_FILE = os.path.join(
    OUTPUT_DIR,
    "feature_scaler.pkl"
)

joblib.dump(
    scaler,
    SCALER_FILE
)

print("\nScaler saved:")
print(SCALER_FILE)

# ============================================================
# SEQUENCE CREATION FUNCTION
# ============================================================

def create_sequences(dataframe, window_size):

    X = []
    y = []

    for bearing in dataframe["bearing"].unique():

        bearing_data = dataframe[
            dataframe["bearing"] == bearing
        ].sort_values("measurement")

        feature_values = bearing_data[
            FEATURE_COLUMNS
        ].values.astype(np.float32)

        rul_values = bearing_data[
            TARGET_COLUMN
        ].values.astype(np.float32)

        # Need at least WINDOW_SIZE measurements
        if len(feature_values) < window_size:
            print(
                f"WARNING: {bearing} has only "
                f"{len(feature_values)} measurements."
            )
            continue

        for i in range(
            window_size - 1,
            len(feature_values)
        ):

            X.append(
                feature_values[
                    i - window_size + 1:i + 1
                ]
            )

            y.append(
                rul_values[i]
            )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )

# ============================================================
# CREATE TRAINING SEQUENCES
# ============================================================

print("\nCreating training sequences...")

X_train, y_train = create_sequences(
    train_df,
    WINDOW_SIZE
)

# ============================================================
# CREATE VALIDATION SEQUENCES
# ============================================================

print("\nCreating validation sequences...")

X_validation, y_validation = create_sequences(
    validation_df,
    WINDOW_SIZE
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("SEQUENCE GENERATION COMPLETED")
print("=" * 70)

print("\nTraining bearings:")
print(TRAIN_BEARINGS)

print("\nValidation bearings:")
print(VALIDATION_BEARINGS)

print("\nX_train shape:")
print(X_train.shape)

print("\ny_train shape:")
print(y_train.shape)

print("\nX_validation shape:")
print(X_validation.shape)

print("\ny_validation shape:")
print(y_validation.shape)

print("\nX_train min:")
print(X_train.min())

print("\nX_train max:")
print(X_train.max())

print("\nX_validation min:")
print(X_validation.min())

print("\nX_validation max:")
print(X_validation.max())

print("\nTraining RUL:")
print(
    "min =",
    y_train.min(),
    "max =",
    y_train.max()
)

print("\nValidation RUL:")
print(
    "min =",
    y_validation.min(),
    "max =",
    y_validation.max()
)

# ============================================================
# SAVE SEQUENCES
# ============================================================

np.save(
    os.path.join(
        OUTPUT_DIR,
        "X_train.npy"
    ),
    X_train
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "y_train.npy"
    ),
    y_train
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "X_validation.npy"
    ),
    X_validation
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "y_validation.npy"
    ),
    y_validation
)

# ============================================================
# SAVE FEATURE NAMES
# ============================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "feature_names.txt"
    ),
    "w"
) as f:

    for feature in FEATURE_COLUMNS:
        f.write(feature + "\n")

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nSaved files:")

print(" - X_train.npy")
print(" - y_train.npy")
print(" - X_validation.npy")
print(" - y_validation.npy")
print(" - feature_scaler.pkl")
print(" - feature_names.txt")

print("\n" + "=" * 70)