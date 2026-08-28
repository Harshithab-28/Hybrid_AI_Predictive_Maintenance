from pathlib import Path
import sys

import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))


# ============================================================
# IMPORT CUSTOM MODEL CLASSES
# IMPORTANT: Must happen before load_model()
# ============================================================

from models.hybrid_transformer_bilstm import (
    PositionalEncoding,
    TransformerEncoder,
    AttentionPooling
)


# ============================================================
# CONFIGURATION
# ============================================================

# IEEE PHM 2012 test sequences
SEQUENCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "sequences"
    / "ieee"
)


# BEST MODEL FROM YOUR MODEL COMPARISON
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "hybrid_transformer_bilstm"
    / "hybrid_transformer_bilstm_ieee_rebalanced.keras"
)


# Output file
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "ieee_predictions.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 PREDICTION CHECK")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nSequence directory:")
print(SEQUENCE_DIR)

print("\nModel:")
print(MODEL_PATH)


# ============================================================
# CHECK FILES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING REQUIRED FILES")
print("=" * 70)


if not SEQUENCE_DIR.exists():
    raise FileNotFoundError(
        f"\nSequence directory not found:\n{SEQUENCE_DIR}"
    )


if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nModel file not found:\n{MODEL_PATH}"
    )


X_TEST_PATH = SEQUENCE_DIR / "X_test.npy"
Y_TEST_PATH = SEQUENCE_DIR / "y_test.npy"


if not X_TEST_PATH.exists():
    raise FileNotFoundError(
        f"\nX_test.npy not found:\n{X_TEST_PATH}"
    )


if not Y_TEST_PATH.exists():
    raise FileNotFoundError(
        f"\ny_test.npy not found:\n{Y_TEST_PATH}"
    )


print("\n✓ All required files found.")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)


X_test = np.load(
    X_TEST_PATH
)

y_test = np.load(
    Y_TEST_PATH
)


print("\nX_test shape:")
print(X_test.shape)

print("\ny_test shape:")
print(y_test.shape)


# ============================================================
# VALIDATE TEST DATA
# ============================================================

if X_test.ndim != 3:
    raise ValueError(
        f"\nExpected X_test to have 3 dimensions "
        f"(samples, sequence_length, features), "
        f"but got shape {X_test.shape}"
    )


if y_test.ndim != 1:
    y_test = y_test.reshape(-1)


if len(X_test) != len(y_test):
    raise ValueError(
        f"\nX_test and y_test sample counts do not match.\n"
        f"X_test: {len(X_test)}\n"
        f"y_test: {len(y_test)}"
    )


print("\n✓ Test data dimensions are valid.")


# ============================================================
# EXPECTED INPUT
# ============================================================

EXPECTED_SEQUENCE_LENGTH = 30
EXPECTED_FEATURES = 20


if X_test.shape[1] != EXPECTED_SEQUENCE_LENGTH:
    raise ValueError(
        f"\nUnexpected sequence length.\n"
        f"Expected: {EXPECTED_SEQUENCE_LENGTH}\n"
        f"Found: {X_test.shape[1]}"
    )


if X_test.shape[2] != EXPECTED_FEATURES:
    raise ValueError(
        f"\nUnexpected number of features.\n"
        f"Expected: {EXPECTED_FEATURES}\n"
        f"Found: {X_test.shape[2]}"
    )


print(
    f"\n✓ Test input confirmed as "
    f"(samples, {EXPECTED_SEQUENCE_LENGTH}, {EXPECTED_FEATURES})"
)


# ============================================================
# ACTUAL RUL STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("ACTUAL RUL STATISTICS")
print("=" * 70)


print(
    f"\nMin  : {y_test.min():.6f}"
)

print(
    f"Max  : {y_test.max():.6f}"
)

print(
    f"Mean : {y_test.mean():.6f}"
)

print(
    f"Std  : {y_test.std():.6f}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED MODEL")
print("=" * 70)


print("\nLoading:")
print(MODEL_PATH)


model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


print("\n✓ Model loaded successfully.")


# ============================================================
# MODEL INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("MODEL INFORMATION")
print("=" * 70)


print("\nModel name:")
print(model.name)

print("\nModel input shape:")
print(model.input_shape)

print("\nModel output shape:")
print(model.output_shape)


# ============================================================
# CRITICAL INPUT COMPATIBILITY CHECK
# ============================================================

model_sequence_length = model.input_shape[1]
model_features = model.input_shape[2]


if model_sequence_length != X_test.shape[1]:
    raise ValueError(
        "\nMODEL / DATA MISMATCH!\n"
        f"Model expects sequence length: {model_sequence_length}\n"
        f"Test data has sequence length: {X_test.shape[1]}"
    )


if model_features != X_test.shape[2]:
    raise ValueError(
        "\nMODEL / DATA MISMATCH!\n"
        f"Model expects features: {model_features}\n"
        f"Test data has features: {X_test.shape[2]}"
    )


print(
    "\n✓ Model input matches test data:"
)

print(
    f"  Model : (None, {model_sequence_length}, {model_features})"
)

print(
    f"  Data  : {X_test.shape}"
)


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)


predictions = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)


# Convert shape:
# (1608, 1) -> (1608,)

predictions = predictions.reshape(-1)


# ============================================================
# RUL RANGE PROTECTION
# ============================================================

# RUL cannot be negative
predictions = np.maximum(
    predictions,
    0
)


# Your IEEE preprocessing uses RUL cap = 125
predictions = np.minimum(
    predictions,
    125
)


# ============================================================
# PREDICTION STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION RESULTS")
print("=" * 70)


print("\nPredicted RUL:")

print(
    f"Min  : {predictions.min():.6f}"
)

print(
    f"Max  : {predictions.max():.6f}"
)

print(
    f"Mean : {predictions.mean():.6f}"
)

print(
    f"Std  : {predictions.std():.6f}"
)


# ============================================================
# FIRST 20 PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 20 PREDICTIONS")
print("=" * 70)


print(
    "\nNo.    Actual RUL    Predicted RUL    Error"
)

print(
    "-" * 55
)


for i, (actual, predicted) in enumerate(
    zip(
        y_test[:20],
        predictions[:20]
    ),
    start=1
):

    error = predicted - actual

    print(
        f"{i:3d}    "
        f"{actual:10.2f}    "
        f"{predicted:13.2f}    "
        f"{error:8.2f}"
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING TEST METRICS")
print("=" * 70)


# Actual - predicted
errors = (
    y_test - predictions
)


# MSE
mse = np.mean(
    errors ** 2
)


# RMSE
rmse = np.sqrt(
    mse
)


# MAE
mae = np.mean(
    np.abs(errors)
)


# ============================================================
# R2 SCORE
# ============================================================

ss_res = np.sum(
    (y_test - predictions) ** 2
)


ss_tot = np.sum(
    (y_test - np.mean(y_test)) ** 2
)


if ss_tot == 0:

    r2 = 0.0

else:

    r2 = 1 - (
        ss_res / ss_tot
    )


# ============================================================
# PRINT METRICS
# ============================================================

print("\n" + "=" * 70)
print("TEST METRICS")
print("=" * 70)


print(
    f"\nMSE  : {mse:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"MAE  : {mae:.4f}"
)

print(
    f"R²   : {r2:.4f}"
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("SAVING PREDICTIONS")
print("=" * 70)


prediction_data = np.column_stack(
    (
        y_test,
        predictions,
        predictions - y_test,
        np.abs(predictions - y_test)
    )
)


np.savetxt(
    OUTPUT_PATH,
    prediction_data,
    delimiter=",",
    header=(
        "actual_rul,"
        "predicted_rul,"
        "error,"
        "absolute_error"
    ),
    comments=""
)


print(
    "\n✓ Predictions saved to:"
)

print(
    OUTPUT_PATH
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)


print(
    f"\nTest samples : {len(y_test)}"
)

print(
    f"Input shape  : {X_test.shape}"
)

print(
    f"Model        : {MODEL_PATH.name}"
)

print(
    f"RMSE         : {rmse:.4f}"
)

print(
    f"MAE          : {mae:.4f}"
)

print(
    f"R²           : {r2:.4f}"
)


print("\n✓ Prediction check completed successfully!")
print("=" * 70)