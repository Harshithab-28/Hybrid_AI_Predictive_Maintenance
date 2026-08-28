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

    # --------------------------------------------------------
    # X AXIS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Y AXIS
    # --------------------------------------------------------

    "y_mean",
    "y_std",
    "y_rms",
    "y_min",
    "y_max",
    "y_peak_to_peak",
    "y_abs_mean",
    "y_crest_factor",
    "y_skewness",
    "y_kurtosis",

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
print("=" * 70)
print("LOADING IEEE FEATURE DATASET")
print("=" * 70)

print()
print("Feature file:")
print(FEATURE_FILE)


if not FEATURE_FILE.exists():

    raise FileNotFoundError(

        f"\nERROR: Feature file not found:\n"
        f"{FEATURE_FILE}\n\n"
        f"Run the IEEE feature extraction pipeline first."

    )


df = pd.read_csv(
    FEATURE_FILE
)


print()
print("Original shape:")
print(df.shape)


# ============================================================
# REQUIRED COLUMNS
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

        "\nERROR: Required columns are missing:\n\n"

        +

        "\n".join(

            f" - {column}"

            for column in missing_columns

        )

    )


print()
print("All required columns found.")


# ============================================================
# KEEP ONLY REQUIRED COLUMNS
# ============================================================

df = df[
    required_columns
].copy()


# ============================================================
# CONVERT NUMERIC COLUMNS
# ============================================================

print()
print("=" * 70)
print("CONVERTING DATA TYPES")
print("=" * 70)


for column in FEATURE_COLUMNS:

    df[column] = pd.to_numeric(

        df[column],

        errors="coerce"

    )


df["measurement"] = pd.to_numeric(

    df["measurement"],

    errors="coerce"

)


df["RUL"] = pd.to_numeric(

    df["RUL"],

    errors="coerce"

)


# ============================================================
# CLEAN INVALID VALUES
# ============================================================

print()
print("=" * 70)
print("CLEANING DATA")
print("=" * 70)


before_cleaning = len(df)


# Replace infinity

df = df.replace(

    [np.inf, -np.inf],

    np.nan

)


# Remove missing bearing / measurement / RUL

df = df.dropna(

    subset=[

        "bearing",

        "measurement",

        "RUL"

    ]

)


# Remove missing feature values

df = df.dropna(

    subset=FEATURE_COLUMNS

)


# Reset index

df = df.reset_index(

    drop=True

)


print()
print(
    "Rows before cleaning:",
    before_cleaning
)

print(
    "Rows after cleaning:",
    len(df)
)


if len(df) == 0:

    raise ValueError(
        "ERROR: No valid rows remain after cleaning."
    )


# ============================================================
# FULL / UNCAPPED RUL
# ============================================================

print()
print("=" * 70)
print("RUL VALIDATION")
print("=" * 70)


# IMPORTANT:
#
# DO NOT CAP RUL TO 125.
#
# The IEEE PHM 2012 data can contain RUL values
# much larger than 125.
#
# Your current data already contains:
#
# max RUL = 2740
#
# We preserve this value.


df["RUL"] = df["RUL"].astype(
    np.float32
)


# RUL cannot be negative.

df["RUL"] = df["RUL"].clip(
    lower=0
)


print()
print(
    "RUL minimum:",
    float(df["RUL"].min())
)

print(
    "RUL maximum:",
    float(df["RUL"].max())
)


# ============================================================
# BEARING INFORMATION
# ============================================================

print()
print("=" * 70)
print("BEARING INFORMATION")
print("=" * 70)


bearings = sorted(

    df["bearing"]
    .astype(str)
    .unique()

)


print()
print(
    "Number of bearings:",
    len(bearings)
)


for bearing in bearings:

    count = np.sum(

        df["bearing"].astype(str)
        == bearing

    )

    print(

        f"{bearing:<15}"
        f"{count:>8} measurements"

    )


# ============================================================
# EXPECTED IEEE PHM BEARING SPLIT
# ============================================================

TRAIN_BEARINGS = [

    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",

]


VALIDATION_BEARINGS = [

    "Bearing3_1",

]


TEST_BEARINGS = [

    "Bearing3_2",

]


print()
print("=" * 70)
print("BEARING-WISE DATASET SPLIT")
print("=" * 70)


print()
print(
    "Training bearings:"
)

for bearing in TRAIN_BEARINGS:

    print(
        "  ",
        bearing
    )


print()
print(
    "Validation bearings:"
)

for bearing in VALIDATION_BEARINGS:

    print(
        "  ",
        bearing
    )


print()
print(
    "Test bearings:"
)

for bearing in TEST_BEARINGS:

    print(
        "  ",
        bearing
    )


# ============================================================
# CHECK BEARINGS
# ============================================================

available_bearings = set(

    df["bearing"]
    .astype(str)
    .unique()

)


requested_bearings = (

    TRAIN_BEARINGS
    +
    VALIDATION_BEARINGS
    +
    TEST_BEARINGS

)


missing_bearings = [

    bearing

    for bearing in requested_bearings

    if bearing not in available_bearings

]


if missing_bearings:

    raise ValueError(

        "\nERROR: Expected bearings were not found:\n"

        +

        "\n".join(

            f" - {bearing}"

            for bearing in missing_bearings

        )

        +

        "\n\nAvailable bearings:\n"

        +

        "\n".join(

            f" - {bearing}"

            for bearing in sorted(
                available_bearings
            )

        )

    )


# ============================================================
# CREATE DATA SPLITS
# ============================================================

train_df = df[

    df["bearing"]
    .astype(str)
    .isin(TRAIN_BEARINGS)

].copy()


validation_df = df[

    df["bearing"]
    .astype(str)
    .isin(VALIDATION_BEARINGS)

].copy()


test_df = df[

    df["bearing"]
    .astype(str)
    .isin(TEST_BEARINGS)

].copy()


print()
print("=" * 70)
print("SPLIT ROW COUNTS")
print("=" * 70)


print(
    "Training rows   :",
    len(train_df)
)

print(
    "Validation rows :",
    len(validation_df)
)

print(
    "Test rows       :",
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


    # --------------------------------------------------------
    # Process every bearing independently
    # --------------------------------------------------------

    for bearing, group in input_df.groupby(

        "bearing",

        sort=False

    ):

        # Sort chronologically

        group = group.sort_values(

            "measurement"

        ).reset_index(

            drop=True

        )


        features = group[
            FEATURE_COLUMNS
        ].to_numpy(

            dtype=np.float32

        )


        rul = group[
            "RUL"
        ].to_numpy(

            dtype=np.float32

        )


        measurements = len(group)


        print()
        print(
            f"Processing {bearing}: "
            f"{measurements} measurements"
        )


        if measurements < window_size:

            print(

                f"WARNING: {bearing} has only "
                f"{measurements} measurements. "
                f"Minimum required = {window_size}. "
                f"Skipping."

            )

            continue


        sequence_count = (

            measurements
            -
            window_size
            +
            1

        )


        print(
            f"Sequences created: "
            f"{sequence_count}"
        )


        # ----------------------------------------------------
        # Sliding window
        # ----------------------------------------------------

        for start in range(

            0,

            sequence_count

        ):

            end = (

                start
                +
                window_size

            )


            # 30 x 20

            X.append(

                features[start:end]

            )


            # Target = RUL of the final
            # measurement in the window

            y.append(

                rul[end - 1]

            )


            bearing_ids.append(

                str(bearing)

            )


    if len(X) == 0:

        raise ValueError(

            "ERROR: No sequences were created."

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
            bearing_ids,
            dtype=str
        )

    )


# ============================================================
# CREATE TRAINING SEQUENCES
# ============================================================

print()
print("=" * 70)
print("CREATING TRAINING SEQUENCES")
print("=" * 70)


X_train_raw, y_train_raw, train_bearing_ids = (

    create_sequences(

        train_df,

        WINDOW_SIZE

    )

)


# ============================================================
# CREATE VALIDATION SEQUENCES
# ============================================================

print()
print("=" * 70)
print("CREATING VALIDATION SEQUENCES")
print("=" * 70)


X_validation_raw, y_validation_raw, validation_bearing_ids = (

    create_sequences(

        validation_df,

        WINDOW_SIZE

    )

)


# ============================================================
# CREATE TEST SEQUENCES
# ============================================================

print()
print("=" * 70)
print("CREATING TEST SEQUENCES")
print("=" * 70)


X_test_raw, y_test_raw, test_bearing_ids = (

    create_sequences(

        test_df,

        WINDOW_SIZE

    )

)


# ============================================================
# RAW SEQUENCE SHAPES
# ============================================================

print()
print("=" * 70)
print("RAW SEQUENCE SHAPES")
print("=" * 70)


print(
    "X_train_raw      :",
    X_train_raw.shape
)

print(
    "y_train_raw      :",
    y_train_raw.shape
)

print(
    "X_validation_raw :",
    X_validation_raw.shape
)

print(
    "y_validation_raw :",
    y_validation_raw.shape
)

print(
    "X_test_raw       :",
    X_test_raw.shape
)

print(
    "y_test_raw       :",
    y_test_raw.shape
)


# ============================================================
# IMPORTANT DATA CHECK
# ============================================================

if X_train_raw.shape[0] < 1000:

    raise ValueError(

        "\nERROR: Training sequence count is too small.\n"

        f"Only {X_train_raw.shape[0]} training sequences "
        f"were created.\n\n"

        "Expected at least 1000 sequences for the "
        "full IEEE PHM training pipeline.\n\n"

        "Check data/processed/ieee_features.csv and "
        "verify that all training bearings contain "
        "their complete measurements."

    )


print()
print(
    "Training sequence count is sufficient."
)


# ============================================================
# TRAINING FEATURE SCALER
# ============================================================

print()
print("=" * 70)
print("FITTING TRAINING FEATURE SCALER")
print("=" * 70)


# IMPORTANT:
#
# Fit scaler ONLY on training data.
#
# Validation and test data must NEVER influence
# the scaler.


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


print()
print(
    "Feature mean shape:",
    feature_mean.shape
)

print(
    "Feature std shape:",
    feature_std.shape
)


# ============================================================
# NORMALIZE FEATURES
# ============================================================

print()
print("=" * 70)
print("NORMALIZING FEATURES")
print("=" * 70)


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


# Replace any numerical problems

X_train = np.nan_to_num(

    X_train,

    nan=0.0,

    posinf=0.0,

    neginf=0.0

)


X_validation = np.nan_to_num(

    X_validation,

    nan=0.0,

    posinf=0.0,

    neginf=0.0

)


X_test = np.nan_to_num(

    X_test,

    nan=0.0,

    posinf=0.0,

    neginf=0.0

)


# ============================================================
# NORMALIZED DATA STATISTICS
# ============================================================

print()
print("=" * 70)
print("NORMALIZED DATA")
print("=" * 70)


print()
print(
    "Training:"
)

print(
    "  shape :",
    X_train.shape
)

print(
    "  min   :",
    float(X_train.min())
)

print(
    "  max   :",
    float(X_train.max())
)

print(
    "  mean  :",
    float(X_train.mean())
)

print(
    "  std   :",
    float(X_train.std())
)


print()
print(
    "Validation:"
)

print(
    "  shape :",
    X_validation.shape
)

print(
    "  min   :",
    float(X_validation.min())
)

print(
    "  max   :",
    float(X_validation.max())
)

print(
    "  mean  :",
    float(X_validation.mean())
)

print(
    "  std   :",
    float(X_validation.std())
)


print()
print(
    "Test:"
)

print(
    "  shape :",
    X_test.shape
)

print(
    "  min   :",
    float(X_test.min())
)

print(
    "  max   :",
    float(X_test.max())
)

print(
    "  mean  :",
    float(X_test.mean())
)

print(
    "  std   :",
    float(X_test.std())
)


# ============================================================
# RUL DISTRIBUTION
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

        f"Total     : "
        f"{len(y)}"

    )

    print(

        f"Min       : "
        f"{y.min():.2f}"

    )

    print(

        f"Max       : "
        f"{y.max():.2f}"

    )

    print(

        f"Mean      : "
        f"{y.mean():.2f}"

    )

    print(

        f"Std       : "
        f"{y.std():.2f}"

    )


# ============================================================
# RUL DISTRIBUTIONS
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
# NO AGGRESSIVE BALANCING
# ============================================================
#
# IMPORTANT:
#
# The previous pipeline balanced the five RUL ranges by
# reducing every range to the smallest range.
#
# That can destroy a large portion of the training data.
#
# Example:
#
# 0-20     = few samples
# 201+     = many samples
#
# If the smallest range contains only a small number of
# samples, all other ranges are thrown away.
#
# This was one of the reasons your X_train became:
#
# (420, 30, 20)
#
# We DO NOT do that here.
#
# We retain ALL training sequences.
#
# Validation and test are also completely untouched.
#
# ============================================================

print()
print("=" * 70)
print("TRAINING DATA")
print("=" * 70)

print()
print(
    "All training sequences will be retained."
)

print(
    "No aggressive RUL downsampling will be performed."
)

print(
    "Training sequences:",
    len(X_train)
)

print(
    "Training targets:",
    len(y_train_raw)
)


# ============================================================
# FINAL TARGET ARRAYS
# ============================================================

y_train = y_train_raw

y_validation = y_validation_raw

y_test = y_test_raw


# ============================================================
# FINAL DATA VALIDATION
# ============================================================

print()
print("=" * 70)
print("FINAL DATA VALIDATION")
print("=" * 70)


# ------------------------------------------------------------
# Dimensions
# ------------------------------------------------------------

if X_train.ndim != 3:

    raise ValueError(
        "X_train must be 3-dimensional."
    )


if X_validation.ndim != 3:

    raise ValueError(
        "X_validation must be 3-dimensional."
    )


if X_test.ndim != 3:

    raise ValueError(
        "X_test must be 3-dimensional."
    )


# ------------------------------------------------------------
# Sequence shape
# ------------------------------------------------------------

expected_shape = (

    WINDOW_SIZE,

    len(FEATURE_COLUMNS)

)


if X_train.shape[1:] != expected_shape:

    raise ValueError(

        f"ERROR: X_train has incorrect shape: "
        f"{X_train.shape}\n"

        f"Expected: (*, {WINDOW_SIZE}, "
        f"{len(FEATURE_COLUMNS)})"

    )


if X_validation.shape[1:] != expected_shape:

    raise ValueError(

        f"ERROR: X_validation has incorrect shape: "
        f"{X_validation.shape}\n"

        f"Expected: (*, {WINDOW_SIZE}, "
        f"{len(FEATURE_COLUMNS)})"

    )


if X_test.shape[1:] != expected_shape:

    raise ValueError(

        f"ERROR: X_test has incorrect shape: "
        f"{X_test.shape}\n"

        f"Expected: (*, {WINDOW_SIZE}, "
        f"{len(FEATURE_COLUMNS)})"

    )


# ------------------------------------------------------------
# X/Y length
# ------------------------------------------------------------

if len(X_train) != len(y_train):

    raise ValueError(
        "Training X/y length mismatch."
    )


if len(X_validation) != len(y_validation):

    raise ValueError(
        "Validation X/y length mismatch."
    )


if len(X_test) != len(y_test):

    raise ValueError(
        "Test X/y length mismatch."
    )


# ------------------------------------------------------------
# Bearing IDs
# ------------------------------------------------------------

if len(X_train) != len(train_bearing_ids):

    raise ValueError(
        "Training bearing ID length mismatch."
    )


if len(X_validation) != len(validation_bearing_ids):

    raise ValueError(
        "Validation bearing ID length mismatch."
    )


if len(X_test) != len(test_bearing_ids):

    raise ValueError(
        "Test bearing ID length mismatch."
    )


print()
print(
    "✓ Data dimensions valid"
)

print(
    "✓ Feature count:",
    len(FEATURE_COLUMNS)
)

print(
    "✓ Window size:",
    WINDOW_SIZE
)

print(
    "✓ Full RUL preserved"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(

    parents=True,

    exist_ok=True

)


print()
print("=" * 70)
print("SAVING DATA")
print("=" * 70)


print()
print(
    "Output directory:"
)

print(
    OUTPUT_DIR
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
# SAVE FEATURE SCALER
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
# SAVE PIPELINE INFORMATION
# ============================================================

pipeline_info = [

    "IEEE PHM 2012",

    "FULL / UNCAPPED RUL",

    f"WINDOW_SIZE={WINDOW_SIZE}",

    f"NUM_FEATURES={len(FEATURE_COLUMNS)}",

    "TRAINING_BALANCING=NONE",

    "SCALER=TRAINING_ONLY",

    "RUL_CAP=NONE",

]


with open(

    OUTPUT_DIR / "pipeline_info.txt",

    "w",

    encoding="utf-8"

) as file:

    for line in pipeline_info:

        file.write(
            line + "\n"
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
    "Saved to:"
)

print(
    OUTPUT_DIR
)


print()
print(
    "FINAL DATASET"
)


print()
print(
    "Training X:",
    X_train.shape
)

print(
    "Training y:",
    y_train.shape
)


print()
print(
    "Validation X:",
    X_validation.shape
)

print(
    "Validation y:",
    y_validation.shape
)


print()
print(
    "Test X:",
    X_test.shape
)

print(
    "Test y:",
    y_test.shape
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
    "Training bearings:",
    sorted(
        np.unique(train_bearing_ids)
    )
)


print(
    "Validation bearings:",
    sorted(
        np.unique(validation_bearing_ids)
    )
)


print(
    "Test bearings:",
    sorted(
        np.unique(test_bearing_ids)
    )
)


print()
print(
    "✓ FULL / UNCAPPED RUL preserved."
)

print(
    "✓ ALL valid training sequences retained."
)

print(
    "✓ No aggressive RUL downsampling."
)

print(
    "✓ Validation data untouched."
)

print(
    "✓ Test data untouched."
)

print(
    "✓ Training-only feature scaler saved."
)

print(
    "✓ 30-step sequences created."
)

print(
    "✓ 20 features per timestep."
)

print("=" * 70)