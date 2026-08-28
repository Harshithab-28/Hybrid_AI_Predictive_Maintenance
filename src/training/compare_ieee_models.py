from pathlib import Path
import sys

import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(PROJECT_DIR / "src")
)


# ============================================================
# IMPORT CUSTOM LAYERS
# ============================================================

from models.hybrid_transformer_bilstm import (
    PositionalEncoding,
    TransformerEncoder,
    AttentionPooling
)


# ============================================================
# DATA
# ============================================================

SEQUENCE_DIR = (
    PROJECT_DIR /
    "data" /
    "sequences" /
    "ieee"
)

X_test = np.load(
    SEQUENCE_DIR / "X_test.npy"
)

y_test = np.load(
    SEQUENCE_DIR / "y_test.npy"
)


# ============================================================
# MODELS
# ============================================================

MODEL_DIR = (
    PROJECT_DIR /
    "models" /
    "hybrid_transformer_bilstm"
)

MODEL_PATHS = [
    MODEL_DIR /
    "hybrid_transformer_bilstm_ieee_rebalanced.keras",

    MODEL_DIR /
    "hybrid_transformer_bilstm_ieee_weighted.keras",

    MODEL_DIR /
    "ieee_balanced.keras",
]


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    actual,
    predicted
):

    error = actual - predicted

    mse = np.mean(
        error ** 2
    )

    rmse = np.sqrt(
        mse
    )

    mae = np.mean(
        np.abs(error)
    )

    ss_res = np.sum(
        (actual - predicted) ** 2
    )

    ss_tot = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    r2 = 1 - (
        ss_res / ss_tot
    )

    return (
        mse,
        rmse,
        mae,
        r2
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 80)
print("IEEE PHM 2012 MODEL COMPARISON")
print("=" * 80)

print("\nTest data:")
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


results = []


for model_path in MODEL_PATHS:

    print("\n" + "=" * 80)

    print(
        "MODEL:",
        model_path.name
    )

    print("=" * 80)

    if not model_path.exists():

        print(
            "ERROR: Model does not exist:"
        )

        print(model_path)

        continue


    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print(
        "Input shape:",
        model.input_shape
    )

    print(
        "Output shape:",
        model.output_shape
    )


    # --------------------------------------------------------
    # Check input compatibility
    # --------------------------------------------------------

    expected_features = (
        model.input_shape[-1]
    )

    actual_features = (
        X_test.shape[-1]
    )

    if expected_features != actual_features:

        print(
            "SKIPPED: Feature mismatch."
        )

        print(
            "Model expects:",
            expected_features
        )

        print(
            "Test data has:",
            actual_features
        )

        continue


    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    predictions = model.predict(
        X_test,
        batch_size=32,
        verbose=0
    ).flatten()


    # --------------------------------------------------------
    # RUL protection
    # --------------------------------------------------------

    predictions = np.maximum(
        predictions,
        0
    )

    predictions = np.minimum(
        predictions,
        125
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mse, rmse, mae, r2 = (
        calculate_metrics(
            y_test,
            predictions
        )
    )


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
        f"R2   : {r2:.4f}"
    )

    print(
        f"Predicted Mean : {predictions.mean():.4f}"
    )

    print(
        f"Predicted Std  : {predictions.std():.4f}"
    )


    results.append(
        (
            model_path.name,
            mse,
            rmse,
            mae,
            r2
        )
    )


# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n\n" + "=" * 80)
print("FINAL MODEL COMPARISON")
print("=" * 80)

print(
    "\nModel"
    " " * 38 +
    "RMSE"
    " " * 8 +
    "MAE"
    " " * 8 +
    "R2"
)

print("-" * 80)


for name, mse, rmse, mae, r2 in results:

    print(
        f"{name:<50}"
        f"{rmse:>8.4f}"
        f"{mae:>10.4f}"
        f"{r2:>10.4f}"
    )


# ============================================================
# BEST MODEL
# ============================================================

if results:

    best_model = max(
        results,
        key=lambda x: x[4]
    )

    print("\n" + "=" * 80)

    print(
        "BEST MODEL BASED ON R2"
    )

    print("=" * 80)

    print(
        "\nModel:",
        best_model[0]
    )

    print(
        f"RMSE: {best_model[2]:.4f}"
    )

    print(
        f"MAE : {best_model[3]:.4f}"
    )

    print(
        f"R2  : {best_model[4]:.4f}"
    )

else:

    print(
        "\nNo compatible models found."
    )