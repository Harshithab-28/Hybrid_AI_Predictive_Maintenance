"""
IEEE PHM 2012
Improved Hybrid Transformer-BiLSTM V2

Corrected project-path handling for Windows.
"""

import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


# ============================================================
# SETTINGS
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

SEQUENCE_LENGTH = 30
NUM_FEATURES = 20
MAX_RUL = 125.0

BATCH_SIZE = 32
EPOCHS = 100
INITIAL_LR = 1e-4


# ============================================================
# CORRECT PROJECT DIRECTORY
# ============================================================

# This file is:
#
# Hybrid-Predictive-Maintenance/
# └── src/
#     └── training/
#         └── train_ieee_improved_v2.py
#
# parents[0] = training
# parents[1] = src
# parents[2] = Hybrid-Predictive-Maintenance

PROJECT_DIR = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_DIR / "src"

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee_improved_v2"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "best_ieee_improved_v2.keras"
)

FINAL_MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm_ieee_improved_v2.keras"
)

PREDICTION_PATH = (
    OUTPUT_DIR
    / "predictions.csv"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("IEEE PHM 2012 - IMPROVED HYBRID TRANSFORMER-BILSTM V2")
print("=" * 70)

print()
print("Project directory:")
print(PROJECT_DIR)

print()
print("Source directory:")
print(SRC_DIR)

print()
print("Data directory:")
print(DATA_DIR)

print()
print("Model directory:")
print(MODEL_DIR)


# ============================================================
# VERIFY PROJECT
# ============================================================

if not PROJECT_DIR.exists():
    raise FileNotFoundError(
        f"Project directory not found:\n{PROJECT_DIR}"
    )

if not SRC_DIR.exists():
    raise FileNotFoundError(
        f"Source directory not found:\n{SRC_DIR}"
    )

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"IEEE clean sequence directory not found:\n{DATA_DIR}"
    )


# ============================================================
# ADD SRC TO PYTHON PATH
# ============================================================

src_string = str(SRC_DIR)

if src_string not in sys.path:
    sys.path.insert(0, src_string)


# ============================================================
# IMPORT MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING HYBRID TRANSFORMER-BILSTM MODEL")
print("=" * 70)

MODEL_SOURCE = (
    SRC_DIR
    / "models"
    / "hybrid_transformer_bilstm.py"
)

print()
print("Model source:")
print(MODEL_SOURCE)


if not MODEL_SOURCE.exists():

    raise FileNotFoundError(
        "\nModel source file not found:\n"
        f"{MODEL_SOURCE}\n\n"
        "Expected structure:\n"
        "src/\n"
        "  models/\n"
        "    hybrid_transformer_bilstm.py"
    )


try:

    from models.hybrid_transformer_bilstm import (
        build_hybrid_model
    )

    print("✓ Hybrid Transformer-BiLSTM imported successfully")

except Exception as e:

    print()
    print("ERROR: Could not import Hybrid Transformer-BiLSTM")
    print(e)

    print()
    print("Python search path:")
    for p in sys.path:
        print(p)

    sys.exit(1)


# ============================================================
# LOAD DATA
# ============================================================

def load_array(filename):

    path = DATA_DIR / filename

    if not path.exists():

        raise FileNotFoundError(
            f"\nMissing dataset file:\n{path}"
        )

    print(f"✓ {filename}")

    return np.load(path).astype(np.float32)


print()
print("=" * 70)
print("LOADING IEEE CLEAN DATA")
print("=" * 70)

X_train = load_array("X_train.npy")
y_train = load_array("y_train.npy")

X_validation = load_array("X_validation.npy")
y_validation = load_array("y_validation.npy")

X_test = load_array("X_test.npy")
y_test = load_array("y_test.npy")


# ============================================================
# SHAPES
# ============================================================

print()
print("Shapes:")

print(
    f"X_train      : {X_train.shape}"
)

print(
    f"y_train      : {y_train.shape}"
)

print(
    f"X_validation : {X_validation.shape}"
)

print(
    f"y_validation : {y_validation.shape}"
)

print(
    f"X_test       : {X_test.shape}"
)

print(
    f"y_test       : {y_test.shape}"
)


# ============================================================
# DATA CHECK
# ============================================================

def check_dataset(name, X, y):

    print()
    print(name)
    print("-" * 50)

    if X.ndim != 3:
        raise ValueError(
            f"{name}: X must have 3 dimensions"
        )

    if y.ndim != 1:
        raise ValueError(
            f"{name}: y must have 1 dimension"
        )

    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"{name}: X/y sample mismatch"
        )

    if X.shape[1] != SEQUENCE_LENGTH:
        raise ValueError(
            f"{name}: expected sequence length "
            f"{SEQUENCE_LENGTH}, got {X.shape[1]}"
        )

    if X.shape[2] != NUM_FEATURES:
        raise ValueError(
            f"{name}: expected "
            f"{NUM_FEATURES} features, got {X.shape[2]}"
        )

    if np.isnan(X).any():
        raise ValueError(f"{name}: NaN found in X")

    if np.isnan(y).any():
        raise ValueError(f"{name}: NaN found in y")

    if np.isinf(X).any():
        raise ValueError(f"{name}: Inf found in X")

    if np.isinf(y).any():
        raise ValueError(f"{name}: Inf found in y")

    print("✓ Valid")

    print(
        "X min:",
        float(X.min())
    )

    print(
        "X max:",
        float(X.max())
    )

    print(
        "X mean:",
        float(X.mean())
    )

    print(
        "X std:",
        float(X.std())
    )

    print(
        "RUL min:",
        float(y.min())
    )

    print(
        "RUL max:",
        float(y.max())
    )

    print(
        "RUL mean:",
        float(y.mean())
    )


check_dataset(
    "Training",
    X_train,
    y_train
)

check_dataset(
    "Validation",
    X_validation,
    y_validation
)

check_dataset(
    "Test",
    X_test,
    y_test
)


# ============================================================
# TARGET NORMALIZATION
# ============================================================

print()
print("=" * 70)
print("NORMALIZING TARGET")
print("=" * 70)

y_train_norm = np.clip(
    y_train / MAX_RUL,
    0.0,
    1.0
).astype(np.float32)

y_validation_norm = np.clip(
    y_validation / MAX_RUL,
    0.0,
    1.0
).astype(np.float32)

y_test_norm = np.clip(
    y_test / MAX_RUL,
    0.0,
    1.0
).astype(np.float32)

print(
    "Training:",
    y_train_norm.min(),
    y_train_norm.max()
)

print(
    "Validation:",
    y_validation_norm.min(),
    y_validation_norm.max()
)

print(
    "Test:",
    y_test_norm.min(),
    y_test_norm.max()
)


# ============================================================
# RUL-AWARE SAMPLE WEIGHTS
# ============================================================

def create_sample_weights(y):

    weights = np.ones(
        len(y),
        dtype=np.float32
    )

    weights[y <= 20] = 5.0

    weights[
        (y > 20) &
        (y <= 50)
    ] = 4.0

    weights[
        (y > 50) &
        (y <= 100)
    ] = 2.5

    weights[
        (y > 100) &
        (y < 125)
    ] = 1.5

    weights[y >= 125] = 0.75

    return weights


sample_weights = create_sample_weights(
    y_train
)


print()
print("=" * 70)
print("RUL-AWARE SAMPLE WEIGHTS")
print("=" * 70)

print(
    "Minimum:",
    sample_weights.min()
)

print(
    "Maximum:",
    sample_weights.max()
)

print(
    "Mean:",
    sample_weights.mean()
)


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING MODEL")
print("=" * 70)

model = build_hybrid_model(
    sequence_length=SEQUENCE_LENGTH,
    num_features=NUM_FEATURES
)

model.summary()


# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=INITIAL_LR,
    clipnorm=1.0
)

model.compile(

    optimizer=optimizer,

    loss=tf.keras.losses.Huber(
        delta=0.08
    ),

    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        ),

        tf.keras.metrics.RootMeanSquaredError(
            name="rmse"
        )
    ]
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            BEST_MODEL_PATH
        ),

        monitor="val_loss",

        save_best_only=True,

        mode="min",

        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=15,

        min_delta=1e-4,

        mode="min",

        restore_best_weights=True,

        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        mode="min",

        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = model.fit(

    X_train,

    y_train_norm,

    sample_weight=sample_weights,

    validation_data=(

        X_validation,

        y_validation_norm
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

if BEST_MODEL_PATH.exists():

    try:

        model = tf.keras.models.load_model(
            BEST_MODEL_PATH,
            compile=False
        )

        print(
            "✓ Best model loaded successfully"
        )

    except Exception as e:

        print(
            "WARNING: Could not reload best model."
        )

        print(e)

        print(
            "Using current model weights."
        )

else:

    print(
        "WARNING: Best model file not found."
    )


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

pred_norm = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
).reshape(-1)


pred_rul = (
    np.clip(
        pred_norm,
        0.0,
        1.0
    )
    * MAX_RUL
)


actual_rul = y_test.astype(
    np.float32
)


# ============================================================
# METRICS
# ============================================================

mae = np.mean(
    np.abs(
        actual_rul -
        pred_rul
    )
)

rmse = np.sqrt(
    np.mean(
        (
            actual_rul -
            pred_rul
        ) ** 2
    )
)

ss_res = np.sum(
    (
        actual_rul -
        pred_rul
    ) ** 2
)

ss_tot = np.sum(
    (
        actual_rul -
        actual_rul.mean()
    ) ** 2
)

r2 = (
    1.0 -
    ss_res / ss_tot
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"MAE  : {mae:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"R²   : {r2:.4f}"
)


print()
print("Prediction statistics:")

print(
    "Minimum:",
    float(pred_rul.min())
)

print(
    "Maximum:",
    float(pred_rul.max())
)

print(
    "Mean:",
    float(pred_rul.mean())
)

print(
    "Std:",
    float(pred_rul.std())
)

print()
print(
    "Predictions constant:",
    np.std(pred_rul) < 1e-6
)


# ============================================================
# RANGE-WISE RESULTS
# ============================================================

print()
print("=" * 70)
print("RANGE-WISE PERFORMANCE")
print("=" * 70)

ranges = [

    ("0-20", 0, 20),

    ("21-50", 21, 50),

    ("51-100", 51, 100),

    ("101-124", 101, 124),

    ("125", 125, 125)
]


print(
    f"{'Range':<12}"
    f"{'Samples':<10}"
    f"{'MAE':<12}"
    f"{'RMSE':<12}"
    f"{'Actual Mean':<15}"
    f"{'Pred Mean':<15}"
)


for label, low, high in ranges:

    mask = (

        (actual_rul >= low) &

        (actual_rul <= high)
    )

    if mask.sum() == 0:
        continue

    actual_range = (
        actual_rul[mask]
    )

    pred_range = (
        pred_rul[mask]
    )

    range_mae = np.mean(
        np.abs(
            actual_range -
            pred_range
        )
    )

    range_rmse = np.sqrt(
        np.mean(
            (
                actual_range -
                pred_range
            ) ** 2
        )
    )

    print(

        f"{label:<12}"

        f"{mask.sum():<10}"

        f"{range_mae:<12.4f}"

        f"{range_rmse:<12.4f}"

        f"{actual_range.mean():<15.4f}"

        f"{pred_range.mean():<15.4f}"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

errors = (
    pred_rul -
    actual_rul
)


prediction_data = np.column_stack(

    (

        np.arange(
            1,
            len(actual_rul) + 1
        ),

        actual_rul,

        pred_rul,

        errors
    )
)


np.savetxt(

    PREDICTION_PATH,

    prediction_data,

    delimiter=",",

    header=(
        "sample,"
        "actual_rul,"
        "predicted_rul,"
        "error"
    ),

    comments="",

    fmt=[
        "%d",
        "%.6f",
        "%.6f",
        "%.6f"
    ]
)


print()
print(
    "✓ Predictions saved:"
)

print(
    PREDICTION_PATH
)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    FINAL_MODEL_PATH
)


print()
print(
    "✓ Final model saved:"
)

print(
    FINAL_MODEL_PATH
)


# ============================================================
# FIRST 20
# ============================================================

print()
print("=" * 70)
print("FIRST 20 PREDICTIONS")
print("=" * 70)

for i in range(
    min(20, len(actual_rul))
):

    print(

        f"{i + 1:<4}"

        f"Actual={actual_rul[i]:8.2f} "

        f"Predicted={pred_rul[i]:8.2f} "

        f"Error={errors[i]:8.2f}"
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)

print()
print(
    f"RMSE: {rmse:.4f}"
)

print(
    f"MAE : {mae:.4f}"
)

print(
    f"R²  : {r2:.4f}"
)

print()
print("MODEL:")
print(FINAL_MODEL_PATH)

print()
print("PREDICTIONS:")
print(PREDICTION_PATH)

print()
print("✓ IEEE Improved V2 completed.")