from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent

SHAP_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee"
    / "explainability"
    / "sample_shap_explanation.csv"
)

UNCERTAINTY_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee"
    / "uncertainty"
    / "monte_carlo_uncertainty.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee"
    / "decision_support"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD SHAP
# ============================================================

print("=" * 70)
print("CONDITION-BASED MAINTENANCE DECISION SUPPORT")
print("=" * 70)

print("\nLoading SHAP results...")

shap_df = pd.read_csv(SHAP_PATH)

print("✓ SHAP data loaded")
print("Columns:", list(shap_df.columns))


# ============================================================
# LOAD UNCERTAINTY
# ============================================================

print("\nLoading uncertainty results...")

uncertainty_df = pd.read_csv(
    UNCERTAINTY_PATH
)

print("✓ Uncertainty data loaded")
print("Columns:", list(uncertainty_df.columns))


# ============================================================
# CORRECT COLUMNS
# ============================================================

PREDICTION_COLUMN = "Predicted_RUL"
UNCERTAINTY_COLUMN = "Prediction_Std"

if PREDICTION_COLUMN not in uncertainty_df.columns:
    raise ValueError(
        f"Missing column: {PREDICTION_COLUMN}"
    )

if UNCERTAINTY_COLUMN not in uncertainty_df.columns:
    raise ValueError(
        f"Missing column: {UNCERTAINTY_COLUMN}"
    )


# ============================================================
# USE FIRST TEST SAMPLE
# ============================================================

predicted_rul = float(
    uncertainty_df[
        PREDICTION_COLUMN
    ].iloc[0]
)

uncertainty = float(
    uncertainty_df[
        UNCERTAINTY_COLUMN
    ].iloc[0]
)


# ============================================================
# RISK LEVEL
# ============================================================

def calculate_risk(rul):

    if rul <= 20:
        return "CRITICAL"

    elif rul <= 50:
        return "HIGH"

    elif rul <= 100:
        return "MEDIUM"

    else:
        return "LOW"


risk_level = calculate_risk(
    predicted_rul
)


# ============================================================
# UNCERTAINTY LEVEL
# ============================================================

def calculate_uncertainty_level(std):

    if std >= 20:
        return "HIGH"

    elif std >= 10:
        return "MEDIUM"

    else:
        return "LOW"


uncertainty_level = (
    calculate_uncertainty_level(
        uncertainty
    )
)


# ============================================================
# SHAP PROCESSING
# ============================================================

shap_df["mean_shap"] = pd.to_numeric(
    shap_df["mean_shap"],
    errors="coerce"
)

shap_df["mean_abs_shap"] = pd.to_numeric(
    shap_df["mean_abs_shap"],
    errors="coerce"
)

shap_df = shap_df.dropna(
    subset=[
        "mean_shap",
        "mean_abs_shap"
    ]
)

shap_df = shap_df.sort_values(
    "mean_abs_shap",
    ascending=False
)

top_features = shap_df.head(5)


# ============================================================
# FEATURE-BASED RECOMMENDATIONS
# ============================================================

recommendations = []


for _, row in top_features.iterrows():

    feature = row["feature"]

    feature_lower = feature.lower()

    if feature_lower == "x_mean":

        recommendations.append(
            "Inspect machine vibration level and rotating component condition."
        )

    elif feature_lower == "x_std":

        recommendations.append(
            "Check vibration variability and inspect bearings for abnormal vibration."
        )

    elif feature_lower == "x_rms":

        recommendations.append(
            "Inspect bearing condition and abnormal vibration energy."
        )

    elif feature_lower == "x_crest_factor":

        recommendations.append(
            "Inspect bearings for impacts, looseness, or early bearing damage."
        )

    elif feature_lower == "x_skewness":

        recommendations.append(
            "Inspect the vibration waveform for abnormal impacts or mechanical defects."
        )

    elif feature_lower == "x_kurtosis":

        recommendations.append(
            "Check for impulsive vibration and possible bearing defects."
        )

    elif feature_lower in [
        "x_min",
        "x_max",
        "x_peak_to_peak",
        "x_abs_mean"
    ]:

        recommendations.append(
            "Inspect vibration amplitude and machine mechanical condition."
        )

    elif feature_lower == "y_mean":

        recommendations.append(
            "Inspect the second vibration axis and check machine operating condition."
        )

    elif feature_lower == "y_std":

        recommendations.append(
            "Check vibration variation and inspect the bearing assembly."
        )

    elif feature_lower == "y_rms":

        recommendations.append(
            "Inspect bearing condition and abnormal vibration energy."
        )

    elif feature_lower == "y_crest_factor":

        recommendations.append(
            "Inspect for bearing impacts, looseness, or localized defects."
        )

    elif feature_lower == "y_skewness":

        recommendations.append(
            "Inspect the vibration waveform for abnormal mechanical behavior."
        )

    elif feature_lower == "y_kurtosis":

        recommendations.append(
            "Check for impulsive vibration and possible bearing defects."
        )

    elif feature_lower in [
        "y_min",
        "y_max",
        "y_peak_to_peak",
        "y_abs_mean"
    ]:

        recommendations.append(
            "Inspect vibration amplitude and machine mechanical condition."
        )


# ============================================================
# RUL-BASED RECOMMENDATION
# ============================================================

if risk_level == "CRITICAL":

    recommendations.append(
        "Immediate maintenance recommended. Consider stopping the machine for inspection."
    )

elif risk_level == "HIGH":

    recommendations.append(
        "Schedule maintenance soon and closely monitor the bearing condition."
    )

elif risk_level == "MEDIUM":

    recommendations.append(
        "Increase monitoring frequency and plan preventive maintenance."
    )

else:

    recommendations.append(
        "Continue normal operation with routine condition monitoring."
    )


# ============================================================
# UNCERTAINTY RECOMMENDATION
# ============================================================

if uncertainty_level == "HIGH":

    recommendations.append(
        "Prediction uncertainty is high. Collect additional sensor data and verify machine condition before making a maintenance decision."
    )

elif uncertainty_level == "MEDIUM":

    recommendations.append(
        "Prediction uncertainty is moderate. Continue monitoring and verify the prediction with additional observations."
    )

else:

    recommendations.append(
        "Prediction uncertainty is low. The predicted RUL can be used with normal maintenance planning."
    )


# ============================================================
# REMOVE DUPLICATES
# ============================================================

recommendations = list(
    dict.fromkeys(recommendations)
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 70)
print("MAINTENANCE DECISION")
print("=" * 70)

print(
    f"\nPredicted RUL          : {predicted_rul:.2f}"
)

print(
    f"Prediction uncertainty : {uncertainty:.2f}"
)

print(
    f"Risk level             : {risk_level}"
)

print(
    f"Uncertainty level      : {uncertainty_level}"
)


print("\nTop influential features:")
print("-" * 50)

for i, (_, row) in enumerate(
    top_features.iterrows(),
    start=1
):

    print(
        f"{i}. {row['feature']:<22} "
        f"SHAP = {row['mean_shap']:.6f}"
    )


print("\nMaintenance Recommendations:")
print("-" * 70)

for i, recommendation in enumerate(
    recommendations,
    start=1
):

    print(
        f"{i}. {recommendation}"
    )


# ============================================================
# SAVE DECISION
# ============================================================

decision_df = pd.DataFrame({

    "Predicted_RUL": [
        predicted_rul
    ],

    "Prediction_Uncertainty": [
        uncertainty
    ],

    "Risk_Level": [
        risk_level
    ],

    "Uncertainty_Level": [
        uncertainty_level
    ],

    "Top_Feature_1": [
        top_features.iloc[0]["feature"]
    ],

    "Top_Feature_2": [
        top_features.iloc[1]["feature"]
    ],

    "Top_Feature_3": [
        top_features.iloc[2]["feature"]
    ],

    "Recommendations": [
        " | ".join(recommendations)
    ]
})


OUTPUT_FILE = (
    OUTPUT_DIR
    / "maintenance_decision.csv"
)

decision_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("✓ MAINTENANCE DECISION SUPPORT COMPLETED")
print("=" * 70)

print("\nSaved to:")
print(OUTPUT_FILE)