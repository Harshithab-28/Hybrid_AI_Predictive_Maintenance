from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = Path("data/raw/CMAPSSData/train_FD001.txt")

OUTPUT_DIR = Path("outputs/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Dataset columns
# --------------------------------------------------

COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
]

COLUMNS += [f"sensor_{i}" for i in range(1, 22)]


SENSOR_COLUMNS = [
    f"sensor_{i}"
    for i in range(1, 22)
]


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_data():

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    return df


# --------------------------------------------------
# Analyze sensor variance
# --------------------------------------------------

def analyze_variance(df):

    variance = df[SENSOR_COLUMNS].var()

    variance_df = (
        variance
        .sort_values()
        .reset_index()
    )

    variance_df.columns = [
        "sensor",
        "variance"
    ]

    return variance_df


# --------------------------------------------------
# Analyze unique values
# --------------------------------------------------

def analyze_unique_values(df):

    unique_values = df[SENSOR_COLUMNS].nunique()

    unique_df = (
        unique_values
        .sort_values()
        .reset_index()
    )

    unique_df.columns = [
        "sensor",
        "unique_values"
    ]

    return unique_df


# --------------------------------------------------
# Analyze correlation
# --------------------------------------------------

def analyze_correlation(df):

    correlation = df[SENSOR_COLUMNS].corr()

    return correlation


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("NASA CMAPSS FD001 SENSOR ANALYSIS")
    print("=" * 70)

    df = load_data()

    # ----------------------------------------------
    # Variance
    # ----------------------------------------------

    variance_df = analyze_variance(df)

    print("\nSensor Variance:")
    print(variance_df.to_string(index=False))

    # ----------------------------------------------
    # Unique values
    # ----------------------------------------------

    unique_df = analyze_unique_values(df)

    print("\nNumber of Unique Values:")
    print(unique_df.to_string(index=False))

    # ----------------------------------------------
    # Correlation
    # ----------------------------------------------

    correlation = analyze_correlation(df)

    print("\nCorrelation Matrix:")
    print(correlation.round(2))

    # ----------------------------------------------
    # Save results
    # ----------------------------------------------

    variance_df.to_csv(
        "outputs/sensor_variance.csv",
        index=False
    )

    unique_df.to_csv(
        "outputs/sensor_unique_values.csv",
        index=False
    )

    correlation.to_csv(
        "outputs/sensor_correlation.csv"
    )

    # ----------------------------------------------
    # Variance plot
    # ----------------------------------------------

    plt.figure(figsize=(12, 6))

    plt.bar(
        variance_df["sensor"],
        variance_df["variance"]
    )

    plt.xticks(
        rotation=90
    )

    plt.xlabel("Sensor")
    plt.ylabel("Variance")
    plt.title("Sensor Variance - NASA CMAPSS FD001")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "sensor_variance.png",
        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Correlation heatmap
    # ----------------------------------------------

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Sensor Correlation - NASA CMAPSS FD001"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "sensor_correlation.png",
        dpi=300
    )

    plt.close()

    print("\nAnalysis completed successfully.")

    print("\nGenerated files:")

    print("outputs/sensor_variance.csv")
    print("outputs/sensor_unique_values.csv")
    print("outputs/sensor_correlation.csv")
    print("outputs/plots/sensor_variance.png")
    print("outputs/plots/sensor_correlation.png")