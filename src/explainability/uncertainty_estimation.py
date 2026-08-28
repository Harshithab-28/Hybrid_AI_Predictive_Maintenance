from pathlib import Path
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent

sys.path.insert(0, str(SRC_DIR))

from models.hybrid_transformer_bilstm import (
    PositionalEncoding,
    TransformerEncoder,
    AttentionPooling
)

# ============================================================
# CUSTOM LOSS
# IMPORTANT: Required to load the trained .keras model
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="Custom",
    name="weighted_huber_loss"
)
def weighted_huber_loss(y_true, y_pred):
    error = y_true - y_pred

    delta = 10.0

    abs_error = tf.abs(error)

    quadratic = tf.minimum(abs_error, delta)

    linear = abs_error - quadratic

    huber = (
        0.5 * tf.square(quadratic)
        + delta * linear
    )

    # Higher weight for low-RUL samples
    weight = 1.0 + 2.0 * tf.exp(
        -y_true / 30.0
    )

    return tf.reduce_mean(
        weight * huber
    )


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm.keras"
)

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
    / "ieee"
    / "uncertainty"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

X_TEST_PATH = DATA_DIR / "X_test.npy"
Y_TEST_PATH = DATA_DIR / "y_test.npy"


# ============================================================
# CONFIG
# ============================================================

N_ITERATIONS = 50

TEST_SAMPLES = 100

CONFIDENCE_LEVEL = 0.95


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - UNCERTAINTY ESTIMATION")
print("=" * 70)

print("\nProject:")
print(PROJECT_DIR)

print("\nModel:")
print(MODEL_PATH)


print("\n" + "=" * 70)
print("LOADING TRAINED MODEL")
print("=" * 70)


model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PositionalEncoding": PositionalEncoding,
        "TransformerEncoder": TransformerEncoder,
        "AttentionPooling": AttentionPooling,
        "weighted_huber_loss": weighted_huber_loss,
        "Custom>weighted_huber_loss": weighted_huber_loss
    },
    compile=False
)

print("\n✓ Model loaded successfully")

print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)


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

print("\nX_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# ============================================================
# SELECT SAMPLES
# ============================================================

X_test_small = X_test[:TEST_SAMPLES]

y_test_small = y_test[:TEST_SAMPLES]

print(
    "\nSamples used for uncertainty:",
    len(X_test_small)
)


# ============================================================
# MONTE CARLO DROPOUT
# ============================================================

print("\n" + "=" * 70)
print("MONTE CARLO DROPOUT")
print("=" * 70)

print(
    f"\nRunning {N_ITERATIONS} stochastic predictions..."
)

all_predictions = []


for i in range(N_ITERATIONS):

    # training=True activates dropout
    predictions = model(
        X_test_small,
        training=True
    ).numpy().reshape(-1)

    all_predictions.append(
        predictions
    )

    if (i + 1) % 10 == 0:

        print(
            f"Completed {i + 1}/{N_ITERATIONS}"
        )


all_predictions = np.asarray(
    all_predictions
)

print("\n✓ Monte Carlo predictions completed")

print(
    "Prediction matrix shape:",
    all_predictions.shape
)


# ============================================================
# STATISTICS
# ============================================================

mean_prediction = np.mean(
    all_predictions,
    axis=0
)

std_prediction = np.std(
    all_predictions,
    axis=0
)


# 95% confidence interval

z_value = 1.96

lower_bound = (
    mean_prediction
    - z_value * std_prediction
)

upper_bound = (
    mean_prediction
    + z_value * std_prediction
)


# Keep RUL in valid range

mean_prediction = np.clip(
    mean_prediction,
    0,
    125
)

lower_bound = np.clip(
    lower_bound,
    0,
    125
)

upper_bound = np.clip(
    upper_bound,
    0,
    125
)


# ============================================================
# CONFIDENCE SCORE
# ============================================================

# Convert uncertainty into a simple confidence score.

confidence_score = (
    1.0
    - (
        std_prediction
        / (
            np.max(std_prediction)
            + 1e-8
        )
    )
)

confidence_score = np.clip(
    confidence_score,
    0,
    1
)

confidence_percentage = (
    confidence_score * 100
)


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame({

    "Actual_RUL":
        y_test_small,

    "Predicted_RUL":
        mean_prediction,

    "Prediction_Std":
        std_prediction,

    "Lower_95_CI":
        lower_bound,

    "Upper_95_CI":
        upper_bound,

    "Confidence_Percentage":
        confidence_percentage
})


# ============================================================
# UNCERTAINTY CATEGORY
# ============================================================

def uncertainty_category(std):

    if std < 2:

        return "Low"

    elif std < 5:

        return "Medium"

    else:

        return "High"


results["Uncertainty_Level"] = (
    results["Prediction_Std"]
    .apply(uncertainty_category)
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    OUTPUT_DIR
    / "monte_carlo_uncertainty.csv"
)

results.to_csv(
    results_path,
    index=False
)


print("\n✓ Uncertainty results saved:")

print(results_path)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("UNCERTAINTY SUMMARY")
print("=" * 70)

print(
    f"\nMean predicted RUL : "
    f"{mean_prediction.mean():.4f}"
)

print(
    f"Mean uncertainty   : "
    f"{std_prediction.mean():.4f}"
)

print(
    f"Minimum uncertainty: "
    f"{std_prediction.min():.4f}"
)

print(
    f"Maximum uncertainty: "
    f"{std_prediction.max():.4f}"
)

print(
    f"Mean confidence    : "
    f"{confidence_percentage.mean():.2f}%"
)


# ============================================================
# PLOT 1
# PREDICTION WITH UNCERTAINTY
# ============================================================

plt.figure(
    figsize=(12, 6)
)

x = np.arange(
    len(mean_prediction)
)

plt.plot(
    x,
    y_test_small,
    label="Actual RUL"
)

plt.plot(
    x,
    mean_prediction,
    label="Predicted RUL"
)

plt.fill_between(
    x,
    lower_bound,
    upper_bound,
    alpha=0.25,
    label="95% Confidence Interval"
)

plt.xlabel(
    "Test Sequence"
)

plt.ylabel(
    "RUL"
)

plt.title(
    "IEEE PHM 2012 - RUL Prediction with Uncertainty"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()


plot_path = (
    OUTPUT_DIR
    / "rul_prediction_uncertainty.png"
)

plt.savefig(
    plot_path,
    dpi=300
)

plt.close()


print(
    "\n✓ Uncertainty plot saved:"
)

print(plot_path)


# ============================================================
# PLOT 2
# PREDICTION STANDARD DEVIATION
# ============================================================

plt.figure(
    figsize=(12, 5)
)

plt.plot(
    x,
    std_prediction
)

plt.xlabel(
    "Test Sequence"
)

plt.ylabel(
    "Prediction Standard Deviation"
)

plt.title(
    "Monte Carlo Dropout Prediction Uncertainty"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()


std_plot_path = (
    OUTPUT_DIR
    / "prediction_uncertainty.png"
)

plt.savefig(
    std_plot_path,
    dpi=300
)

plt.close()


print(
    "\n✓ Standard deviation plot saved:"
)

print(std_plot_path)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("UNCERTAINTY ESTIMATION COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(
    "✓",
    results_path
)

print(
    "✓",
    plot_path
)

print(
    "✓",
    std_plot_path
)

print("\n✓ DONE")