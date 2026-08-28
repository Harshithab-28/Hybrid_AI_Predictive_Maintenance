from pathlib import Path
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import shap
import matplotlib.pyplot as plt

# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent

sys.path.insert(0, str(SRC_DIR))

# Import custom model layers
from models.hybrid_transformer_bilstm import (
    PositionalEncoding,
    TransformerEncoder,
    AttentionPooling
)

# ============================================================
# CONFIGURATION
# ============================================================

# Use the model that was successfully trained/evaluated
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm.keras"
)

# IEEE cleaned sequence data
DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

X_TEST_PATH = DATA_DIR / "X_test.npy"
Y_TEST_PATH = DATA_DIR / "y_test.npy"

# Output directory
OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee"
    / "explainability"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# FEATURE NAMES
# ============================================================

FEATURE_NAMES = [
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

# ============================================================
# CHECK PATHS
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - SHAP EXPLAINABILITY")
print("=" * 70)

print("\nProject:")
print(PROJECT_DIR)

print("\nModel:")
print(MODEL_PATH)

print("\nTest data:")
print(X_TEST_PATH)
print(Y_TEST_PATH)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nModel file not found:\n{MODEL_PATH}"
    )

if not X_TEST_PATH.exists():
    raise FileNotFoundError(
        f"\nX_test file not found:\n{X_TEST_PATH}"
    )

if not Y_TEST_PATH.exists():
    raise FileNotFoundError(
        f"\ny_test file not found:\n{Y_TEST_PATH}"
    )

# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED HYBRID TRANSFORMER-BiLSTM MODEL")
print("=" * 70)

# IMPORTANT:
# compile=False prevents Keras from trying to restore
# the custom weighted_huber_loss function.

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PositionalEncoding": PositionalEncoding,
        "TransformerEncoder": TransformerEncoder,
        "AttentionPooling": AttentionPooling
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

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

X_test = X_test.astype(np.float32)
y_test = y_test.astype(np.float32)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# ============================================================
# CHECK FEATURE COUNT
# ============================================================

if X_test.shape[-1] != len(FEATURE_NAMES):
    raise ValueError(
        f"\nFeature mismatch!\n"
        f"X_test has {X_test.shape[-1]} features, "
        f"but FEATURE_NAMES has {len(FEATURE_NAMES)} names."
    )

print(
    f"\n✓ Number of features: {len(FEATURE_NAMES)}"
)

# ============================================================
# MODEL PREDICTION TEST
# ============================================================

print("\n" + "=" * 70)
print("TESTING MODEL PREDICTION")
print("=" * 70)

test_prediction = model(
    X_test[:5],
    training=False
).numpy()

test_prediction = np.asarray(
    test_prediction
).reshape(-1)

print("\n✓ Model prediction successful")

for i in range(min(5, len(test_prediction))):
    print(
        f"Sample {i + 1}: "
        f"Actual={y_test[i]:.2f}, "
        f"Predicted={test_prediction[i]:.2f}"
    )

# ============================================================
# SELECT SHAP SAMPLES
# ============================================================

# Keep this small because SHAP can be computationally expensive.

BACKGROUND_SIZE = 20
EXPLAIN_SIZE = 20

background = X_test[:BACKGROUND_SIZE]

X_explain = X_test[:EXPLAIN_SIZE]
y_explain = y_test[:EXPLAIN_SIZE]

print("\n" + "=" * 70)
print("SHAP DATA SELECTION")
print("=" * 70)

print(
    "\nBackground samples:",
    len(background)
)

print(
    "Samples to explain:",
    len(X_explain)
)

# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

print("\n" + "=" * 70)
print("CREATING SHAP EXPLAINER")
print("=" * 70)

print(
    "\nUsing GradientExplainer..."
)

explainer = shap.GradientExplainer(
    model,
    background
)

print(
    "✓ SHAP explainer created"
)

# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING SHAP VALUES")
print("=" * 70)

print(
    "\nThis may take some time..."
)

shap_values = explainer.shap_values(
    X_explain
)

print(
    "\n✓ SHAP values calculated"
)

# ============================================================
# HANDLE SHAP OUTPUT
# ============================================================

if isinstance(shap_values, list):
    shap_values = shap_values[0]

shap_values = np.asarray(
    shap_values
)

print(
    "Raw SHAP shape:",
    shap_values.shape
)

# ============================================================
# FIX SHAP OUTPUT DIMENSION
# ============================================================

if shap_values.ndim == 4:
    shap_values = np.squeeze(
        shap_values,
        axis=-1
    )

print(
    "Final SHAP shape:",
    shap_values.shape
)

# Expected:

# X_explain:
# (20, 30, 20)

# SHAP:
# (20, 30, 20)

if shap_values.ndim != 3:
    raise ValueError(
        f"\nUnexpected SHAP shape: "
        f"{shap_values.shape}"
    )

if shap_values.shape[-1] != len(FEATURE_NAMES):
    raise ValueError(
        f"\nSHAP feature mismatch.\n"
        f"SHAP features: {shap_values.shape[-1]}\n"
        f"Feature names: {len(FEATURE_NAMES)}"
    )

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING FEATURE IMPORTANCE")
print("=" * 70)

# Average absolute SHAP values across:
#
# 1. samples
# 2. time steps

feature_importance = np.mean(
    np.abs(shap_values),
    axis=(0, 1)
)

importance_df = pd.DataFrame(
    {
        "feature": FEATURE_NAMES,
        "mean_abs_shap": feature_importance
    }
)

importance_df = (
    importance_df
    .sort_values(
        "mean_abs_shap",
        ascending=False
    )
    .reset_index(drop=True)
)

# ============================================================
# PRINT TOP FEATURES
# ============================================================

print("\nTOP 20 IMPORTANT FEATURES")
print("-" * 60)

for i, row in importance_df.iterrows():

    print(
        f"{i + 1:2d}. "
        f"{row['feature']:<22} "
        f"{row['mean_abs_shap']:.6f}"
    )

# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

importance_path = (
    OUTPUT_DIR
    / "shap_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print(
    "\n✓ Feature importance saved:"
)

print(
    importance_path
)

# ============================================================
# FEATURE IMPORTANCE PLOT
# ============================================================

print(
    "\nCreating feature importance plot..."
)

plt.figure(
    figsize=(10, 8)
)

plt.barh(
    importance_df["feature"],
    importance_df["mean_abs_shap"]
)

plt.xlabel(
    "Mean Absolute SHAP Value"
)

plt.ylabel(
    "Sensor Feature"
)

plt.title(
    "SHAP Feature Importance - RUL Prediction"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plot_path = (
    OUTPUT_DIR
    / "shap_feature_importance.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "\n✓ Feature importance plot saved:"
)

print(
    plot_path
)

# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

predictions = model(
    X_explain,
    training=False
).numpy()

predictions = np.asarray(
    predictions
).reshape(-1)

# ============================================================
# SAMPLE SHAP EXPLANATION
# ============================================================

sample_index = 0

sample_shap = shap_values[
    sample_index
]

sample_X = X_explain[
    sample_index
]

sample_actual = y_explain[
    sample_index
]

sample_prediction = predictions[
    sample_index
]

print("\n" + "=" * 70)
print("SAMPLE EXPLANATION")
print("=" * 70)

print(
    f"\nActual RUL    : "
    f"{sample_actual:.2f}"
)

print(
    f"Predicted RUL : "
    f"{sample_prediction:.2f}"
)

# ============================================================
# AVERAGE SHAP ACROSS TIME
# ============================================================

sample_feature_shap = np.mean(
    sample_shap,
    axis=0
)

sample_df = pd.DataFrame(
    {
        "feature": FEATURE_NAMES,
        "mean_shap": sample_feature_shap,
        "mean_abs_shap": np.abs(
            sample_feature_shap
        )
    }
)

sample_df = (
    sample_df
    .sort_values(
        "mean_abs_shap",
        ascending=False
    )
    .reset_index(drop=True)
)

print(
    "\nFEATURE CONTRIBUTIONS"
)

print(
    sample_df.to_string(
        index=False
    )
)

# ============================================================
# SAVE SAMPLE EXPLANATION
# ============================================================

sample_path = (
    OUTPUT_DIR
    / "sample_shap_explanation.csv"
)

sample_df.to_csv(
    sample_path,
    index=False
)

print(
    "\n✓ Sample explanation saved:"
)

print(
    sample_path
)

# ============================================================
# SAMPLE SHAP BAR PLOT
# ============================================================

print(
    "\nCreating sample SHAP plot..."
)

top_sample = sample_df.head(10)

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    top_sample["feature"][::-1],
    top_sample["mean_shap"][::-1]
)

plt.xlabel(
    "SHAP Value"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top SHAP Feature Contributions - Sample 1"
)

plt.tight_layout()

sample_plot_path = (
    OUTPUT_DIR
    / "sample_shap_contributions.png"
)

plt.savefig(
    sample_plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "\n✓ Sample SHAP plot saved:"
)

print(
    sample_plot_path
)

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("SHAP EXPLAINABILITY COMPLETED")
print("=" * 70)

print(
    "\n✓ Feature importance CSV:"
)

print(
    importance_path
)

print(
    "\n✓ Feature importance plot:"
)

print(
    plot_path
)

print(
    "\n✓ Sample explanation CSV:"
)

print(
    sample_path
)

print(
    "\n✓ Sample SHAP contribution plot:"
)

print(
    sample_plot_path
)

print("\n✓ DONE")