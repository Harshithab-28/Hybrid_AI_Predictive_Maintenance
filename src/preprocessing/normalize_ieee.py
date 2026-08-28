from pathlib import Path

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib


# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_DIR = Path("data/processed/ieee")

OUTPUT_DIR = Path("data/processed/ieee_normalized")

SCALER_PATH = OUTPUT_DIR / "scaler.pkl"


# --------------------------------------------------
# Feature columns
# --------------------------------------------------

FEATURE_COLUMNS = [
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


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 70)
    print("IEEE PHM 2012 FEATURE NORMALIZATION")
    print("=" * 70)

    # --------------------------------------------------
    # Load datasets
    # --------------------------------------------------

    train_df = pd.read_csv(
        INPUT_DIR / "train.csv"
    )

    validation_df = pd.read_csv(
        INPUT_DIR / "validation.csv"
    )

    test_df = pd.read_csv(
        INPUT_DIR / "test.csv"
    )

    print(
        f"\nTraining rows: {len(train_df)}"
    )

    print(
        f"Validation rows: {len(validation_df)}"
    )

    print(
        f"Test rows: {len(test_df)}"
    )

    print(
        f"\nNumber of features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    # --------------------------------------------------
    # Check columns
    # --------------------------------------------------

    for column in FEATURE_COLUMNS:

        if column not in train_df.columns:
            raise ValueError(
                f"Missing feature column: {column}"
            )

    # --------------------------------------------------
    # Create scaler
    # --------------------------------------------------

    scaler = MinMaxScaler()

    # IMPORTANT:
    # Fit ONLY on training data
    scaler.fit(
        train_df[FEATURE_COLUMNS]
    )

    # --------------------------------------------------
    # Transform
    # --------------------------------------------------

    train_df[FEATURE_COLUMNS] = scaler.transform(
        train_df[FEATURE_COLUMNS]
    )

    validation_df[FEATURE_COLUMNS] = scaler.transform(
        validation_df[FEATURE_COLUMNS]
    )

    test_df[FEATURE_COLUMNS] = scaler.transform(
        test_df[FEATURE_COLUMNS]
    )

    # --------------------------------------------------
    # Create output directory
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # Save normalized datasets
    # --------------------------------------------------

    train_df.to_csv(
        OUTPUT_DIR / "train_normalized.csv",
        index=False
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation_normalized.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test_normalized.csv",
        index=False
    )

    # --------------------------------------------------
    # Save scaler
    # --------------------------------------------------

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("NORMALIZATION RESULTS")
    print("=" * 70)

    print(
        "\nTraining feature minimum:",
        train_df[FEATURE_COLUMNS].min().min()
    )

    print(
        "Training feature maximum:",
        train_df[FEATURE_COLUMNS].max().max()
    )

    print(
        "\nValidation feature minimum:",
        validation_df[FEATURE_COLUMNS].min().min()
    )

    print(
        "Validation feature maximum:",
        validation_df[FEATURE_COLUMNS].max().max()
    )

    print(
        "\nTest feature minimum:",
        test_df[FEATURE_COLUMNS].min().min()
    )

    print(
        "Test feature maximum:",
        test_df[FEATURE_COLUMNS].max().max()
    )

    print("\nSaved:")

    print(
        OUTPUT_DIR / "train_normalized.csv"
    )

    print(
        OUTPUT_DIR / "validation_normalized.csv"
    )

    print(
        OUTPUT_DIR / "test_normalized.csv"
    )

    print(
        SCALER_PATH
    )

    print(
        "\nNormalization completed successfully!"
    )


if __name__ == "__main__":
    main()