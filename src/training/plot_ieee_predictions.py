from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_rul"
    / "evaluation"
    / "final_evaluation_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "ieee"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - PREDICTION PLOTS")
print("=" * 70)

print("\nProject:")
print(PROJECT_ROOT)

print("\nPrediction file:")
print(PREDICTION_PATH)


# ============================================================
# CHECK FILE
# ============================================================

if not PREDICTION_PATH.exists():
    raise FileNotFoundError(
        f"\nPrediction file not found:\n{PREDICTION_PATH}"
    )


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(PREDICTION_PATH)

print("\nColumns found:")
print(df.columns.tolist())


# ============================================================
# COLUMN NAMES
# ============================================================

# Your current CSV contains:
#
# Bearing_ID
# Actual_RUL
# Predicted_RUL
# Error
# Absolute_Error

actual = df["Actual_RUL"].to_numpy(dtype=float)
predicted = df["Predicted_RUL"].to_numpy(dtype=float)


# ============================================================
# BASIC INFORMATION
# ============================================================

print("\nNumber of samples:", len(df))

print("Actual RUL range:")
print(
    f"Minimum = {actual.min():.4f}, "
    f"Maximum = {actual.max():.4f}"
)

print("Predicted RUL range:")
print(
    f"Minimum = {predicted.min():.4f}, "
    f"Maximum = {predicted.max():.4f}"
)


# ============================================================
# 1. ACTUAL VS PREDICTED RUL
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    actual,
    label="Actual RUL",
    linewidth=2
)

plt.plot(
    predicted,
    label="Predicted RUL",
    linewidth=2
)

plt.xlabel("Test Sequence")
plt.ylabel("RUL")

plt.title(
    "IEEE PHM 2012 - Actual vs Predicted RUL"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "actual_vs_predicted_rul.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n✓ Actual vs Predicted RUL plot saved:")
print(output_file)


# ============================================================
# 2. SCATTER PLOT
# ============================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.5
)

minimum = min(
    actual.min(),
    predicted.min()
)

maximum = max(
    actual.max(),
    predicted.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    linewidth=2,
    label="Ideal Prediction"
)

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")

plt.title(
    "IEEE PHM 2012 - Actual vs Predicted RUL"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "actual_vs_predicted_scatter.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("✓ Scatter plot saved:")
print(output_file)


# ============================================================
# 3. PREDICTION ERROR
# ============================================================

error = predicted - actual

plt.figure(figsize=(12, 5))

plt.plot(
    error,
    linewidth=1.5,
    label="Prediction Error"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=2,
    label="Zero Error"
)

plt.xlabel("Test Sequence")
plt.ylabel("Prediction Error")

plt.title(
    "IEEE PHM 2012 - Prediction Error"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "prediction_error.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("✓ Prediction error plot saved:")
print(output_file)


# ============================================================
# 4. ERROR DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    error,
    bins=30,
    alpha=0.7
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2
)

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")

plt.title(
    "IEEE PHM 2012 - Prediction Error Distribution"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "prediction_error_distribution.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("✓ Error distribution saved:")
print(output_file)


# ============================================================
# 5. ABSOLUTE ERROR
# ============================================================

absolute_error = np.abs(error)

plt.figure(figsize=(12, 5))

plt.plot(
    absolute_error,
    linewidth=1.5
)

plt.xlabel("Test Sequence")
plt.ylabel("Absolute Error")

plt.title(
    "IEEE PHM 2012 - Absolute Prediction Error"
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "absolute_prediction_error.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("✓ Absolute error plot saved:")
print(output_file)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PLOTS GENERATED SUCCESSFULLY")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print("✓", file.name)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)