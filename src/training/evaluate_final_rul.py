"""
FINAL RUL EVALUATION
IEEE PHM 2012 - Hybrid Transformer-BiLSTM

Evaluates the final post-processed RUL predictions.
"""

import os
import sys
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, PROJECT_ROOT)

print("=" * 70)
print("FINAL RUL EVALUATION")
print("IEEE PHM 2012 - HYBRID TRANSFORMER-BILSTM")
print("=" * 70)

print()
print("Project:")
print(PROJECT_ROOT)


# ============================================================
# PATHS
# ============================================================

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "sequences",
    "ieee_clean"
)

PREDICTION_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_rul",
    "final_rul_predictions.csv"
)

SUMMARY_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_rul",
    "final_bearing_rul_summary.csv"
)

EVALUATION_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_rul",
    "evaluation"
)

os.makedirs(EVALUATION_DIR, exist_ok=True)


# ============================================================
# CHECK FILES
# ============================================================

print()
print("=" * 70)
print("CHECKING FILES")
print("=" * 70)

required_files = {
    "X_test": os.path.join(DATA_DIR, "X_test.npy"),
    "y_test": os.path.join(DATA_DIR, "y_test.npy"),
    "bearing_ids": os.path.join(DATA_DIR, "test_bearing_ids.npy"),
    "predictions": PREDICTION_FILE,
}

for name, path in required_files.items():
    if os.path.exists(path):
        print(f"✓ {name}: {path}")
    else:
        print(f"✗ Missing {name}: {path}")
        sys.exit(1)


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

X_test = np.load(required_files["X_test"])
y_test = np.load(required_files["y_test"])

bearing_ids = np.load(
    required_files["bearing_ids"],
    allow_pickle=True
)

print()
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)
print("Bearing IDs :", bearing_ids.shape)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("LOADING FINAL PREDICTIONS")
print("=" * 70)

pred_df = pd.read_csv(PREDICTION_FILE)

print()
print("Prediction file:")
print(PREDICTION_FILE)

print()
print("Columns:")
print(list(pred_df.columns))


# ============================================================
# FIND ACTUAL / PREDICTED COLUMNS
# ============================================================

actual_candidates = [
    "Actual_RUL",
    "Actual",
    "actual_rul",
    "actual",
    "y_true",
    "true_rul"
]

prediction_candidates = [
    "Final_Predicted_RUL",
    "Final_RUL",
    "Predicted_RUL",
    "Predicted",
    "predicted_rul",
    "prediction",
    "y_pred"
]

actual_col = None
prediction_col = None

for col in actual_candidates:
    if col in pred_df.columns:
        actual_col = col
        break

for col in prediction_candidates:
    if col in pred_df.columns:
        prediction_col = col
        break


# ============================================================
# FALLBACK COLUMN DETECTION
# ============================================================

if actual_col is None:
    for col in pred_df.columns:
        if "actual" in col.lower():
            actual_col = col
            break

if prediction_col is None:
    for col in pred_df.columns:
        col_lower = col.lower()

        if (
            "final" in col_lower
            and "pred" in col_lower
        ):
            prediction_col = col
            break

if prediction_col is None:
    for col in pred_df.columns:
        col_lower = col.lower()

        if "pred" in col_lower:
            prediction_col = col
            break


# ============================================================
# VALIDATE COLUMNS
# ============================================================

if actual_col is None:
    print()
    print("ERROR: Could not find actual RUL column.")
    print("Available columns:")
    print(pred_df.columns.tolist())
    sys.exit(1)

if prediction_col is None:
    print()
    print("ERROR: Could not find prediction column.")
    print("Available columns:")
    print(pred_df.columns.tolist())
    sys.exit(1)


print()
print("Actual column     :", actual_col)
print("Prediction column :", prediction_col)


# ============================================================
# EXTRACT VALUES
# ============================================================

actual = pred_df[actual_col].astype(float).to_numpy()
predicted = pred_df[prediction_col].astype(float).to_numpy()


# ============================================================
# LENGTH VALIDATION
# ============================================================

if len(actual) != len(predicted):
    print()
    print("ERROR: Actual and predicted lengths do not match.")
    print("Actual    :", len(actual))
    print("Predicted :", len(predicted))
    sys.exit(1)

if len(actual) != len(y_test):
    print()
    print("WARNING:")
    print("Prediction CSV length differs from y_test length.")
    print("CSV :", len(actual))
    print("Test:", len(y_test))

if len(actual) != len(bearing_ids):
    print()
    print("WARNING:")
    print("Prediction CSV length differs from bearing ID length.")
    print("CSV :", len(actual))
    print("IDs :", len(bearing_ids))


# ============================================================
# CLEAN VALUES
# ============================================================

valid_mask = (
    np.isfinite(actual)
    &
    np.isfinite(predicted)
)

actual = actual[valid_mask]
predicted = predicted[valid_mask]

if len(actual) == 0:
    print("ERROR: No valid prediction values.")
    sys.exit(1)


# ============================================================
# CLIP PREDICTIONS
# ============================================================

predicted = np.clip(
    predicted,
    0.0,
    125.0
)


# ============================================================
# OVERALL METRICS
# ============================================================

mae = mean_absolute_error(
    actual,
    predicted
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)

r2 = r2_score(
    actual,
    predicted
)


# ============================================================
# PRINT OVERALL RESULTS
# ============================================================

print()
print("=" * 70)
print("OVERALL FINAL RUL RESULTS")
print("=" * 70)

print()
print(f"Samples : {len(actual)}")
print(f"MAE     : {mae:.4f}")
print(f"RMSE    : {rmse:.4f}")
print(f"R²      : {r2:.4f}")


# ============================================================
# STATISTICS
# ============================================================

print()
print("=" * 70)
print("PREDICTION STATISTICS")
print("=" * 70)

print()
print(f"Actual minimum     : {np.min(actual):.4f}")
print(f"Actual maximum     : {np.max(actual):.4f}")
print(f"Actual mean        : {np.mean(actual):.4f}")
print(f"Actual std         : {np.std(actual):.4f}")

print()

print(f"Predicted minimum  : {np.min(predicted):.4f}")
print(f"Predicted maximum  : {np.max(predicted):.4f}")
print(f"Predicted mean     : {np.mean(predicted):.4f}")
print(f"Predicted std      : {np.std(predicted):.4f}")


# ============================================================
# ERROR
# ============================================================

errors = predicted - actual
absolute_errors = np.abs(errors)

print()
print("=" * 70)
print("ERROR STATISTICS")
print("=" * 70)

print()
print(f"Mean error         : {np.mean(errors):.4f}")
print(f"Minimum error      : {np.min(errors):.4f}")
print(f"Maximum error      : {np.max(errors):.4f}")
print(f"Mean absolute err. : {np.mean(absolute_errors):.4f}")


# ============================================================
# RANGE-WISE EVALUATION
# ============================================================

print()
print("=" * 70)
print("RANGE-WISE PERFORMANCE")
print("=" * 70)

# IMPORTANT:
# This is the corrected section.
ranges = [
    ("0-20", 0, 20),
    ("21-50", 21, 50),
    ("51-100", 51, 100),
    ("101-124", 101, 124),
    ("125", 125, 125),
]

range_results = []

print()
print(
    f"{'Range':<12}"
    f"{'Samples':<10}"
    f"{'MAE':<12}"
    f"{'RMSE':<12}"
    f"{'Actual Mean':<15}"
    f"{'Pred Mean':<15}"
)

print("-" * 76)

for range_name, low, high in ranges:

    mask = (
        (actual >= low)
        &
        (actual <= high)
    )

    count = int(np.sum(mask))

    if count == 0:
        continue

    range_actual = actual[mask]
    range_predicted = predicted[mask]

    range_mae = mean_absolute_error(
        range_actual,
        range_predicted
    )

    range_rmse = np.sqrt(
        mean_squared_error(
            range_actual,
            range_predicted
        )
    )

    actual_mean = np.mean(
        range_actual
    )

    predicted_mean = np.mean(
        range_predicted
    )

    print(
        f"{range_name:<12}"
        f"{count:<10}"
        f"{range_mae:<12.4f}"
        f"{range_rmse:<12.4f}"
        f"{actual_mean:<15.4f}"
        f"{predicted_mean:<15.4f}"
    )

    range_results.append({
        "Range": range_name,
        "Samples": count,
        "MAE": range_mae,
        "RMSE": range_rmse,
        "Actual_Mean": actual_mean,
        "Predicted_Mean": predicted_mean
    })


# ============================================================
# SAVE RANGE RESULTS
# ============================================================

range_df = pd.DataFrame(
    range_results
)

range_output = os.path.join(
    EVALUATION_DIR,
    "range_wise_performance.csv"
)

range_df.to_csv(
    range_output,
    index=False
)

print()
print("✓ Range-wise results saved:")
print(range_output)


# ============================================================
# BEARING-WISE PERFORMANCE
# ============================================================

print()
print("=" * 70)
print("BEARING-WISE PERFORMANCE")
print("=" * 70)

# Make sure IDs match the prediction length.
if len(bearing_ids) >= len(pred_df):

    bearing_ids_used = np.asarray(
        bearing_ids[:len(pred_df)]
    )

    # Apply same valid mask if lengths match.
    if len(bearing_ids_used) == len(valid_mask):
        bearing_ids_used = bearing_ids_used[valid_mask]

else:

    bearing_ids_used = np.array(
        ["Unknown"] * len(actual),
        dtype=object
    )


bearing_results = []

unique_bearings = np.unique(
    bearing_ids_used
)

for bearing in unique_bearings:

    mask = (
        bearing_ids_used.astype(str)
        == str(bearing)
    )

    if np.sum(mask) == 0:
        continue

    bearing_actual = actual[mask]
    bearing_predicted = predicted[mask]

    bearing_mae = mean_absolute_error(
        bearing_actual,
        bearing_predicted
    )

    bearing_rmse = np.sqrt(
        mean_squared_error(
            bearing_actual,
            bearing_predicted
        )
    )

    bearing_r2 = np.nan

    if len(bearing_actual) > 1:
        if np.std(bearing_actual) > 0:
            bearing_r2 = r2_score(
                bearing_actual,
                bearing_predicted
            )

    print()
    print(f"Bearing: {bearing}")
    print(f"Samples              : {len(bearing_actual)}")
    print(
        f"Actual mean RUL      : "
        f"{np.mean(bearing_actual):.4f}"
    )
    print(
        f"Predicted mean RUL   : "
        f"{np.mean(bearing_predicted):.4f}"
    )
    print(
        f"Actual final RUL     : "
        f"{bearing_actual[-1]:.4f}"
    )
    print(
        f"Predicted final RUL  : "
        f"{bearing_predicted[-1]:.4f}"
    )
    print(
        f"Bearing MAE          : "
        f"{bearing_mae:.4f}"
    )
    print(
        f"Bearing RMSE         : "
        f"{bearing_rmse:.4f}"
    )

    bearing_results.append({
        "Bearing_ID": str(bearing),
        "Samples": len(bearing_actual),
        "Actual_RUL_Mean": np.mean(bearing_actual),
        "Predicted_RUL_Mean": np.mean(bearing_predicted),
        "Actual_RUL_Min": np.min(bearing_actual),
        "Predicted_RUL_Min": np.min(bearing_predicted),
        "Actual_RUL_Max": np.max(bearing_actual),
        "Predicted_RUL_Max": np.max(bearing_predicted),
        "Actual_Final_RUL": bearing_actual[-1],
        "Predicted_Final_RUL": bearing_predicted[-1],
        "MAE": bearing_mae,
        "RMSE": bearing_rmse,
        "R2": bearing_r2
    })


# ============================================================
# SAVE BEARING RESULTS
# ============================================================

bearing_df = pd.DataFrame(
    bearing_results
)

bearing_output = os.path.join(
    EVALUATION_DIR,
    "bearing_wise_performance.csv"
)

bearing_df.to_csv(
    bearing_output,
    index=False
)

print()
print("✓ Bearing-wise results saved:")
print(bearing_output)


# ============================================================
# FINAL PREDICTION TABLE
# ============================================================

result_df = pd.DataFrame({
    "Actual_RUL": actual,
    "Predicted_RUL": predicted,
    "Error": predicted - actual,
    "Absolute_Error": np.abs(
        predicted - actual
    )
})

if len(bearing_ids_used) == len(result_df):
    result_df.insert(
        0,
        "Bearing_ID",
        bearing_ids_used.astype(str)
    )


prediction_output = os.path.join(
    EVALUATION_DIR,
    "final_evaluation_predictions.csv"
)

result_df.to_csv(
    prediction_output,
    index=False
)

print()
print("✓ Detailed evaluation predictions saved:")
print(prediction_output)


# ============================================================
# METRICS SUMMARY
# ============================================================

metrics_df = pd.DataFrame([
    {
        "Metric": "MAE",
        "Value": mae
    },
    {
        "Metric": "RMSE",
        "Value": rmse
    },
    {
        "Metric": "R2",
        "Value": r2
    },
    {
        "Metric": "Samples",
        "Value": len(actual)
    }
])

metrics_output = os.path.join(
    EVALUATION_DIR,
    "final_metrics.csv"
)

metrics_df.to_csv(
    metrics_output,
    index=False
)


# ============================================================
# SHOW FINAL PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("FIRST 20 FINAL PREDICTIONS")
print("=" * 70)

display_count = min(
    20,
    len(actual)
)

for i in range(display_count):

    bearing_text = ""

    if i < len(bearing_ids_used):
        bearing_text = (
            f"Bearing={bearing_ids_used[i]} "
        )

    print(
        f"{i + 1:<5}"
        f"{bearing_text}"
        f"Actual={actual[i]:8.2f} "
        f"Predicted={predicted[i]:8.2f} "
        f"Error={predicted[i] - actual[i]:8.2f}"
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("FINAL EVALUATION COMPLETED")
print("=" * 70)

print()
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print()
print("Files generated:")

print()
print("Metrics:")
print(metrics_output)

print()
print("Range-wise:")
print(range_output)

print()
print("Bearing-wise:")
print(bearing_output)

print()
print("Detailed predictions:")
print(prediction_output)

print()
print("✓ Done.")