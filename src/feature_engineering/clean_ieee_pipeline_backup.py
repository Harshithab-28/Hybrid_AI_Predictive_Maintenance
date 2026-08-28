import os
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# IEEE PHM 2012 CLEAN SEQUENCE PIPELINE
# FULL / UNCAPPED RUL
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 CLEAN SEQUENCE PIPELINE")
print("FULL / UNCAPPED RUL")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\HARSHITHA\Downloads\ALL PROJECTS"
    r"\Hybrid-Predictive-Maintenance"
)

FEATURE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "ieee_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)


# ============================================================
# SETTINGS
# ============================================================

WINDOW_SIZE = 30

RANDOM_SEED = 42


# ============================================================
# FEATURE COLUMNS
# ============================================================

FEATURE_COLUMNS = [

    # X-axis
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

    # Y-axis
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


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(RANDOM_SEED)

random.seed(RANDOM_SEED)


# ============================================================
# LOAD FEATURE DATASET
# ============================================================

print()
print("Loading IEEE feature dataset:")
print(FEATURE_FILE)


if not FEATURE_FILE.exists():

    raise FileNotFoundError(
        f"\nERROR: Feature file not found:\n"
        f"{FEATURE_FILE}\n\n"
        f"Run the feature extraction script first."
    )


df = pd.read_csv(
    FEATURE_FILE
)


print(
    "Shape:",
    df.shape
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = (
    FEATURE_COLUMNS
    +
    [
        "bearing",
        "measurement",
        "RUL"
    ]
)


missing_columns = [

    column
    for column in required_columns
    if column not in df.columns

]


if missing_columns:

    raise ValueError(
        "\nERROR: Missing required columns:\n"
        +
        "\n".join(
            f" - {column}"
            for column in missing_columns
        )
    )


# ============================================================
# CLEAN DATA
# ============================================================

print()
print("=" * 70)
print("CLEANING DATA")
print("=" * 70)


df = df[
    required_columns
].copy()


# Convert feature columns to numeric

for column in FEATURE_COLUMNS:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


df["RUL"] = pd.to_numeric(
    df["RUL"],
    errors="coerce"
)


df["measurement"] = pd.to_numeric(
    df["measurement"],
    errors="coerce"
)


# Remove invalid rows

before_cleaning = len(df)


df = df.dropna(
    subset=[
        "bearing",
        "measurement",
        "RUL"
    ]
)


df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


df = df.dropna(
    subset=FEATURE_COLUMNS
)


df = df.reset_index(
    drop=True
)


print(
    "Rows before cleaning:",
    before_cleaning
)

print(
    "Rows after cleaning:",
    len(df)
)


# ============================================================
# IMPORTANT:
# NO RUL CAP
# ============================================================

print()
print("=" * 70)
print("RUL VALIDATION")
print("=" * 70)


# Keep actual FULL RUL.
#
# DO NOT use:
#
# df["RUL"] = df["RUL"].clip(
#     lower=0,
#     upper=125
# )
#
# The IEEE PHM 2012 dataset can contain RUL values
# greater than 125.
#
# We preserve them.


df["RUL"] = df["RUL"].astype(
    np.float32
)


# RUL cannot physically be negative.

df["RUL"] = df["RUL"].clip(
    lower=0
)


print(
    "RUL range:",
    df["RUL"].min(),
    "to",
    df["RUL"].max()
)


# ============================================================
# BEARING INFORMATION
# ============================================================

bearings = sorted(
    df["bearing"].unique()
)


print()
print(
    "Bearings:",
    len(bearings)
)


for bearing in bearings:

    count = np.sum(
        df["bearing"] == bearing
    )

    print(
        f"  {bearing}: "
        f"{count} measurements"
    )


# ============================================================
# BEARING-WISE SPLIT
# ============================================================

#
# IMPORTANT:
#
# We split by bearing rather than randomly splitting
# measurements.
#
# This prevents leakage between measurements from the
# same bearing.
#


TRAIN_BEARINGS = [

    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2"

]


VALIDATION_BEARINGS = [

    "Bearing3_1"

]


TEST_BEARINGS = [

    "Bearing3_2"

]


print()
print("=" * 70)
print("BEARING-WISE SPLIT")
print("=" * 70)


print(
    "Training bearings:",
    TRAIN_BEARINGS
)


print(
    "Validation bearings:",
    VALIDATION_BEARINGS
)


print(
    "Test bearings:",
    TEST_BEARINGS
)


# ============================================================
# CHECK BEARINGS
# ============================================================

available_bearings = set(
    df["bearing"].unique()
)


for bearing in (
    TRAIN_BEARINGS
    +
    VALIDATION_BEARINGS
    +
    TEST_BEARINGS
):

    if bearing not in available_bearings:

        raise ValueError(
            f"\nERROR: Bearing not found: {bearing}"
        )


# ============================================================
# CREATE SPLITS
# ============================================================

train_df = df[
    df["bearing"].isin(
        TRAIN_BEARINGS
    )
].copy()


validation_df = df[
    df["bearing"].isin(
        VALIDATION_BEARINGS
    )
].copy()


test_df = df[
    df["bearing"].isin(
        TEST_BEARINGS
    )
].copy()


print()
print("Rows:")

print(
    "Train:",
    len(train_df)
)

print(
    "Validation:",
    len(validation_df)
)

print(
    "Test:",
    len(test_df)
)


# ============================================================
# SEQUENCE CREATION
# ============================================================

def create_sequences(
    input_df,
    window_size
):

    X = []

    y = []

    bearing_ids = []


    for bearing, group in input_df.groupby(
        "bearing",
        sort=False
    ):

        group = group.sort_values(
            "measurement"
        ).reset_index(
            drop=True
        )


        features = group[
            FEATURE_COLUMNS
        ].values.astype(
            np.float32
        )


        rul = group[
            "RUL"
        ].values.astype(
            np.float32
        )


        measurements = len(group)


        if measurements < window_size:

            print(
                f"WARNING: {bearing} has only "
                f"{measurements} measurements. "
                f"Skipping."
            )

            continue


        for start in range(
            0,
            measurements - window_size + 1
        ):

            end = (
                start
                +
                window_size
            )


            X.append(
                features[start:end]
            )


            # Target is RUL of the final
            # measurement in the window.

            y.append(
                rul[end - 1]
            )


            bearing_ids.append(
                bearing
            )


    if len(X) == 0:

        raise ValueError(
            "No sequences were created."
        )


    return (

        np.asarray(
            X,
            dtype=np.float32
        ),

        np.asarray(
            y,
            dtype=np.float32
        ),

        np.asarray(
            bearing_ids
        )

    )


# ============================================================
# CREATE RAW SEQUENCES
# ============================================================

print()
print("=" * 70)
print("RAW SEQUENCES")
print("=" * 70)


X_train_raw, y_train_raw, train_bearing_ids = (
    create_sequences(
        train_df,
        WINDOW_SIZE
    )
)


X_validation_raw, y_validation_raw, validation_bearing_ids = (
    create_sequences(
        validation_df,
        WINDOW_SIZE
    )
)


X_test_raw, y_test_raw, test_bearing_ids = (
    create_sequences(
        test_df,
        WINDOW_SIZE
    )
)


print(
    "Train:",
    X_train_raw.shape,
    y_train_raw.shape
)


print(
    "Validation:",
    X_validation_raw.shape,
    y_validation_raw.shape
)


print(
    "Test:",
    X_test_raw.shape,
    y_test_raw.shape
)


# ============================================================
# TRAINING FEATURE SCALER
# ============================================================

print()
print("=" * 70)
print("TRAIN SCALER")
print("=" * 70)


# Fit scaler ONLY on training data.

train_flat = X_train_raw.reshape(
    -1,
    X_train_raw.shape[-1]
)


feature_mean = np.mean(
    train_flat,
    axis=0
).astype(
    np.float32
)


feature_std = np.std(
    train_flat,
    axis=0
).astype(
    np.float32
)


# Prevent division by zero.

feature_std[
    feature_std < 1e-8
] = 1.0


print(
    "Mean shape:",
    feature_mean.shape
)


print(
    "Std shape:",
    feature_std.shape
)


# ============================================================
# NORMALIZE FEATURES
# ============================================================

X_train = (
    X_train_raw
    -
    feature_mean
) / feature_std


X_validation = (
    X_validation_raw
    -
    feature_mean
) / feature_std


X_test = (
    X_test_raw
    -
    feature_mean
) / feature_std


X_train = X_train.astype(
    np.float32
)


X_validation = X_validation.astype(
    np.float32
)


X_test = X_test.astype(
    np.float32
)


print()
print("=" * 70)
print("NORMALIZED DATA")
print("=" * 70)


print(
    "Train:",
    X_train.min(),
    X_train.max(),
    X_train.mean(),
    X_train.std()
)


print(
    "Validation:",
    X_validation.min(),
    X_validation.max(),
    X_validation.mean(),
    X_validation.std()
)


print(
    "Test:",
    X_test.min(),
    X_test.max(),
    X_test.mean(),
    X_test.std()
)


# ============================================================
# RUL DISTRIBUTION FUNCTION
# ============================================================

def print_distribution(
    title,
    y
):

    print()
    print(title)

    print(
        f"0-20      : "
        f"{np.sum((y >= 0) & (y <= 20))}"
    )

    print(
        f"21-50     : "
        f"{np.sum((y > 20) & (y <= 50))}"
    )

    print(
        f"51-100    : "
        f"{np.sum((y > 50) & (y <= 100))}"
    )

    print(
        f"101-200   : "
        f"{np.sum((y > 100) & (y <= 200))}"
    )

    print(
        f"201+      : "
        f"{np.sum(y > 200)}"
    )

    print(
        f"Total     : {len(y)}"
    )

    print(
        f"Min       : {y.min():.2f}"
    )

    print(
        f"Max       : {y.max():.2f}"
    )

    print(
        f"Mean      : {y.mean():.2f}"
    )


# ============================================================
# ORIGINAL DISTRIBUTIONS
# ============================================================

print()
print("=" * 70)
print("RUL DISTRIBUTIONS")
print("=" * 70)


print_distribution(
    "TRAIN DISTRIBUTION",
    y_train_raw
)


print_distribution(
    "VALIDATION DISTRIBUTION",
    y_validation_raw
)


print_distribution(
    "TEST DISTRIBUTION",
    y_test_raw
)


# ============================================================
# BALANCING
# ============================================================

#
# IMPORTANT:
#
# We balance only the TRAINING set.
#
# Validation and test remain completely untouched.
#
# This avoids changing the real evaluation distribution.
#


print()
print("=" * 70)
print("BALANCING TRAINING DATA")
print("=" * 70)


def get_rul_range_indices(y):

    ranges = {

        "0-20": np.where(
            (y >= 0)
            &
            (y <= 20)
        )[0],

        "21-50": np.where(
            (y > 20)
            &
            (y <= 50)
        )[0],

        "51-100": np.where(
            (y > 50)
            &
            (y <= 100)
        )[0],

        "101-200": np.where(
            (y > 100)
            &
            (y <= 200)
        )[0],

        "201+": np.where(
            y > 200
        )[0]
    }

    return ranges


train_indices_by_range = (
    get_rul_range_indices(
        y_train_raw
    )
)


for name, indices in (
    train_indices_by_range.items()
):

    print(
        f"{name:<10}: "
        f"{len(indices)}"
    )


# ============================================================
# BALANCE WITHOUT OVERSAMPLING TOO AGGRESSIVELY
# ============================================================

non_empty_counts = [

    len(indices)

    for indices
    in train_indices_by_range.values()

    if len(indices) > 0
]


if not non_empty_counts:

    raise ValueError(
        "No valid RUL samples found."
    )


target_count = min(
    non_empty_counts
)


print()
print(
    "Target count per RUL range:",
    target_count
)


balanced_indices = []


for name, indices in (
    train_indices_by_range.items()
):

    if len(indices) == 0:

        print(
            f"WARNING: RUL range {name} "
            f"contains no samples."
        )

        continue


    if len(indices) > target_count:

        selected = np.random.choice(
            indices,
            size=target_count,
            replace=False
        )

    else:

        selected = indices


    balanced_indices.extend(
        selected.tolist()
    )


balanced_indices = np.asarray(
    balanced_indices,
    dtype=np.int64
)


# Shuffle the balanced training data.

np.random.shuffle(
    balanced_indices
)


X_train = X_train[
    balanced_indices
]


y_train = y_train_raw[
    balanced_indices
]


train_bearing_ids = train_bearing_ids[
    balanced_indices
]


print()
print(
    "BALANCED TRAIN:",
    X_train.shape,
    y_train.shape
)


print()
print("BALANCED TRAIN DISTRIBUTION")


print_distribution(
    "",
    y_train
)


# ============================================================
# FINAL DATA VALIDATION
# ============================================================

if X_train.ndim != 3:

    raise ValueError(
        "Training X must be 3-dimensional."
    )


if X_validation.ndim != 3:

    raise ValueError(
        "Validation X must be 3-dimensional."
    )


if X_test.ndim != 3:

    raise ValueError(
        "Test X must be 3-dimensional."
    )


if len(X_train) != len(y_train):

    raise ValueError(
        "Training X/y length mismatch."
    )


if len(X_validation) != len(
    y_validation_raw
):

    raise ValueError(
        "Validation X/y length mismatch."
    )


if len(X_test) != len(
    y_test_raw
):

    raise ValueError(
        "Test X/y length mismatch."
    )


# ============================================================
# FINAL TARGET ARRAYS
# ============================================================

y_validation = y_validation_raw

y_test = y_test_raw


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SAVE TRAINING DATA
# ============================================================

np.save(
    OUTPUT_DIR / "X_train.npy",
    X_train
)


np.save(
    OUTPUT_DIR / "y_train.npy",
    y_train
)


np.save(
    OUTPUT_DIR / "train_bearing_ids.npy",
    train_bearing_ids
)


# ============================================================
# SAVE VALIDATION DATA
# ============================================================

np.save(
    OUTPUT_DIR / "X_validation.npy",
    X_validation
)


np.save(
    OUTPUT_DIR / "y_validation.npy",
    y_validation
)


np.save(
    OUTPUT_DIR / "validation_bearing_ids.npy",
    validation_bearing_ids
)


# ============================================================
# SAVE TEST DATA
# ============================================================

np.save(
    OUTPUT_DIR / "X_test.npy",
    X_test
)


np.save(
    OUTPUT_DIR / "y_test.npy",
    y_test
)


np.save(
    OUTPUT_DIR / "test_bearing_ids.npy",
    test_bearing_ids
)


# ============================================================
# SAVE SCALER
# ============================================================

np.save(
    OUTPUT_DIR / "feature_mean.npy",
    feature_mean
)


np.save(
    OUTPUT_DIR / "feature_std.npy",
    feature_std
)


# ============================================================
# SAVE FEATURE INFORMATION
# ============================================================

with open(
    OUTPUT_DIR / "feature_columns.txt",
    "w",
    encoding="utf-8"
) as file:

    for column in FEATURE_COLUMNS:

        file.write(
            column
            +
            "\n"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)


print()
print(
    "Saved to:",
    OUTPUT_DIR
)


print()
print(
    "Training:",
    X_train.shape
)


print(
    "Validation:",
    X_validation.shape
)


print(
    "Test:",
    X_test.shape
)


print()
print(
    "Training RUL:",
    f"{y_train.min():.2f}",
    "to",
    f"{y_train.max():.2f}"
)


print(
    "Validation RUL:",
    f"{y_validation.min():.2f}",
    "to",
    f"{y_validation.max():.2f}"
)


print(
    "Test RUL:",
    f"{y_test.min():.2f}",
    "to",
    f"{y_test.max():.2f}"
)


print()
print(
    "✓ FULL / UNCAPPED RUL preserved."
)


print(
    "✓ Training data balanced."
)


print(
    "✓ Validation data untouched."
)


print(
    "✓ Test data untouched."
)


print("=" * 70)