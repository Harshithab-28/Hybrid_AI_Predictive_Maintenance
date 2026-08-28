import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

SRC_DIR = os.path.join(PROJECT_DIR, "src")

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

print("=" * 70)
print("SPECIFIC RUL PREDICTION - V3")
print("=" * 70)

print("\nProject:")
print(PROJECT_DIR)

# ============================================================
# IMPORT CUSTOM MODEL CLASSES
# ============================================================

print("\nLoading custom model classes...")

try:
    from models.hybrid_transformer_bilstm import (
        PositionalEncoding,
        TransformerEncoder,
        AttentionPooling,
        build_hybrid_model
    )

    print("✓ Custom classes imported successfully")

except Exception as e:
    print("ERROR importing custom classes:")
    print(e)
    sys.exit(1)

# ============================================================
# DATA PATH
# ============================================================

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "sequences",
    "ieee_clean"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "hybrid_transformer_bilstm",
    "hybrid_transformer_bilstm_ieee_improved_v3.keras"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "ieee_specific_rul_v3"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

PREDICTION_FILE = os.path.join(
    OUTPUT_DIR,
    "specific_rul_predictions.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "bearing_wise_rul_summary.csv"
)

# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

bearing_ids_path = os.path.join(
    DATA_DIR,
    "test_bearing_ids.npy"
)

if not os.path.exists(bearing_ids_path):
    print("ERROR: test_bearing_ids.npy not found")
    sys.exit(1)

bearing_ids = np.load(
    bearing_ids_path,
    allow_pickle=True
)

print("\nX_test      :", X_test.shape)
print("y_test      :", y_test.shape)
print("Bearing IDs :", bearing_ids.shape)

if len(X_test) != len(y_test):
    print("ERROR: X_test and y_test size mismatch")
    sys.exit(1)

if len(X_test) != len(bearing_ids):
    print("ERROR: X_test and bearing IDs size mismatch")
    sys.exit(1)

print("✓ Test data valid")
print("✓ Samples:", len(X_test))
print("✓ Sequence length:", X_test.shape[1])
print("✓ Sensors:", X_test.shape[2])

# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING V3 MODEL")
print("=" * 70)

print("\nModel:")
print(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print("\nERROR: V3 model not found")
    print(MODEL_PATH)
    sys.exit(1)

try:

    custom_objects = {
        "PositionalEncoding": PositionalEncoding,
        "TransformerEncoder": TransformerEncoder,
        "AttentionPooling": AttentionPooling
    }

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=custom_objects,
        compile=False
    )

    print("\n✓ Model loaded successfully")

except Exception as e:

    print("\nERROR loading model:")
    print(e)
    sys.exit(1)

print("\nModel input :", model.input_shape)
print("Model output:", model.output_shape)

# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING V3 RUL PREDICTIONS")
print("=" * 70)

raw_predictions = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)

raw_predictions = np.asarray(raw_predictions).reshape(-1)

print("\nRaw model output:")
print("Min :", raw_predictions.min())
print("Max :", raw_predictions.max())
print("Mean:", raw_predictions.mean())

# ============================================================
# NORMALIZED RUL CONVERSION
# ============================================================

if raw_predictions.max() <= 1.5:

    print("\n⚠ Normalized RUL detected")
    print("✓ Converting 0-1 output to 0-125 RUL")

    predictions = raw_predictions * 125.0

else:

    print("\n✓ Model output already appears to be actual RUL")

    predictions = raw_predictions

# Safety clipping

predictions = np.clip(
    predictions,
    0,
    125
)

# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n" + "=" * 70)
print("FINAL V3 TEST RESULTS")
print("=" * 70)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print("\nPrediction statistics:")
print(f"Minimum : {predictions.min():.4f}")
print(f"Maximum : {predictions.max():.4f}")
print(f"Mean    : {predictions.mean():.4f}")
print(f"Std     : {predictions.std():.4f}")

print("\nActual RUL statistics:")
print(f"Minimum : {y_test.min():.4f}")
print(f"Maximum : {y_test.max():.4f}")
print(f"Mean    : {y_test.mean():.4f}")
print(f"Std     : {y_test.std():.4f}")

# ============================================================
# CREATE PREDICTION DATAFRAME
# ============================================================

results = pd.DataFrame({
    "Bearing_ID": bearing_ids.astype(str),
    "Actual_RUL": y_test.astype(float),
    "Predicted_RUL": predictions.astype(float)
})

results["Error"] = (
    results["Predicted_RUL"]
    - results["Actual_RUL"]
)

results["Absolute_Error"] = (
    results["Error"].abs()
)

# ============================================================
# SAVE ALL PREDICTIONS
# ============================================================

results.to_csv(
    PREDICTION_FILE,
    index=False
)

print("\n✓ Predictions saved:")
print(PREDICTION_FILE)

# ============================================================
# BEARING-WISE SUMMARY
# ============================================================

summary_rows = []

for bearing_id, group in results.groupby(
    "Bearing_ID",
    sort=False
):

    actual = group["Actual_RUL"].values
    predicted = group["Predicted_RUL"].values

    bearing_mae = mean_absolute_error(
        actual,
        predicted
    )

    bearing_rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    summary_rows.append({

        "Bearing_ID": bearing_id,

        "Samples": len(group),

        "Actual_RUL_Mean":
            np.mean(actual),

        "Predicted_RUL_Mean":
            np.mean(predicted),

        "Actual_RUL_Min":
            np.min(actual),

        "Predicted_RUL_Min":
            np.min(predicted),

        "Actual_RUL_Max":
            np.max(actual),

        "Predicted_RUL_Max":
            np.max(predicted),

        "Actual_Final_RUL":
            actual[-1],

        "Predicted_Final_RUL":
            predicted[-1],

        "MAE":
            bearing_mae,

        "RMSE":
            bearing_rmse
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print("\n✓ Bearing-wise summary saved:")
print(SUMMARY_FILE)

# ============================================================
# DISPLAY BEARING RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BEARING-WISE RESULTS")
print("=" * 70)

for _, row in summary_df.iterrows():

    print(
        f"\nBearing: {row['Bearing_ID']}"
    )

    print(
        f"Samples              : {int(row['Samples'])}"
    )

    print(
        f"Actual mean RUL      : "
        f"{row['Actual_RUL_Mean']:.2f}"
    )

    print(
        f"Predicted mean RUL   : "
        f"{row['Predicted_RUL_Mean']:.2f}"
    )

    print(
        f"Actual final RUL     : "
        f"{row['Actual_Final_RUL']:.2f}"
    )

    print(
        f"Predicted final RUL  : "
        f"{row['Predicted_Final_RUL']:.2f}"
    )

    print(
        f"Bearing MAE          : "
        f"{row['MAE']:.2f}"
    )

    print(
        f"Bearing RMSE         : "
        f"{row['RMSE']:.2f}"
    )

# ============================================================
# FIRST 20
# ============================================================

print("\n" + "=" * 70)
print("FIRST 20 PREDICTIONS")
print("=" * 70)

for i in range(min(20, len(results))):

    row = results.iloc[i]

    print(
        f"{i+1:<3} "
        f"Bearing={str(row['Bearing_ID']):<15} "
        f"Actual={row['Actual_RUL']:8.2f} "
        f"Predicted={row['Predicted_RUL']:8.2f} "
        f"Error={row['Error']:8.2f}"
    )

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("V3 SPECIFIC RUL PREDICTION COMPLETED")
print("=" * 70)

print(f"\nOverall MAE : {mae:.4f}")
print(f"Overall RMSE: {rmse:.4f}")
print(f"Overall R²  : {r2:.4f}")

print("\nModel:")
print(MODEL_PATH)

print("\nPredictions:")
print(PREDICTION_FILE)

print("\nBearing summary:")
print(SUMMARY_FILE)

print("\n✓ Done.")