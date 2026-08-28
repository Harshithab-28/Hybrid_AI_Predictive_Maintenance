from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# IEEE PHM 2012 SEQUENCE CREATION
# NORMALIZED + BALANCED
# ============================================================

WINDOW_SIZE = 30
RUL_CAP = 125
RANDOM_SEED = 42

# Number of samples to keep in each RUL range
TARGET_COUNT = 1000


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLUMNS = [

    # X-axis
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

    # Y-axis
    "y_mean",
    "y_std",
    "y_rms",
    "y_min",
    "y_max",
    "y_peak_to_peak",
    "y_abs_mean",
    "y_crest_factor",
    "y_skewness",
    "y_kurtosis",
]


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee_features.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_balanced"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

X_PATH = OUTPUT_DIR / "X_train.npy"
Y_PATH = OUTPUT_DIR / "y_train.npy"
IDS_PATH = OUTPUT_DIR / "train_bearing_ids.npy"

DISTRIBUTION_PATH = (
    OUTPUT_DIR
    / "balanced_training_distribution.csv"
)

SCALER_MEAN_PATH = (
    OUTPUT_DIR
    / "feature_scaler_mean.npy"
)

SCALER_STD_PATH = (
    OUTPUT_DIR
    / "feature_scaler_std.npy"
)

FEATURE_NAMES_PATH = (
    OUTPUT_DIR
    / "feature_names.txt"
)


# ============================================================
# CREATE SEQUENCES
# ============================================================

def create_sequences(df):

    X = []
    y = []
    ids = []

    print("\nCreating sliding windows...")

    for bearing, group in df.groupby("bearing"):

        group = (
            group
            .sort_values("measurement")
            .reset_index(drop=True)
        )

        features = group[
            FEATURE_COLUMNS
        ].to_numpy(
            dtype=np.float32
        )

        rul = group[
            "RUL"
        ].to_numpy(
            dtype=np.float32
        )

        if len(group) < WINDOW_SIZE:

            print(
                f"Skipping {bearing}: "
                f"only {len(group)} measurements"
            )

            continue

        number_of_windows = (
            len(group)
            - WINDOW_SIZE
            + 1
        )

        for i in range(number_of_windows):

            X.append(
                features[
                    i:i + WINDOW_SIZE
                ]
            )

            # Target = RUL at the end
            # of the current window
            y.append(
                rul[
                    i + WINDOW_SIZE - 1
                ]
            )

            ids.append(
                bearing
            )

        print(
            f"{bearing}: "
            f"{len(group)} rows -> "
            f"{number_of_windows} windows"
        )

    return (
        np.asarray(
            X,
            dtype=np.float32
        ),
        np.asarray(
            y,
            dtype=np.float32
        ),
        np.asarray(
            ids
        )
    )


# ============================================================
# BALANCE RUL DISTRIBUTION
# ============================================================

def balance_data(
    X,
    y,
    ids
):

    print(
        "\nBalancing training data..."
    )

    ranges = {

        "0-20": (
            (y >= 0)
            &
            (y <= 20)
        ),

        "21-50": (
            (y > 20)
            &
            (y <= 50)
        ),

        "51-100": (
            (y > 50)
            &
            (y <= 100)
        ),

        "101-124": (
            (y > 100)
            &
            (y < 125)
        ),

        "125": (
            y == 125
        )
    }

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    selected_indices = []

    print(
        f"\nTarget samples per RUL range: "
        f"{TARGET_COUNT}"
    )

    for name, mask in ranges.items():

        indices = np.where(mask)[0]

        original_count = len(
            indices
        )

        if original_count == 0:

            print(
                f"{name:<10}: "
                f"0 samples - SKIPPED"
            )

            continue

        if original_count > TARGET_COUNT:

            selected = rng.choice(
                indices,
                size=TARGET_COUNT,
                replace=False
            )

            action = "undersampled"

        elif original_count < TARGET_COUNT:

            selected = rng.choice(
                indices,
                size=TARGET_COUNT,
                replace=True
            )

            action = "oversampled"

        else:

            selected = indices

            action = "unchanged"

        selected_indices.extend(
            selected.tolist()
        )

        print(
            f"{name:<10}: "
            f"{original_count:>5} -> "
            f"{len(selected):>5} "
            f"({action})"
        )

    if not selected_indices:

        raise ValueError(
            "No samples selected during balancing."
        )

    selected_indices = np.asarray(
        selected_indices,
        dtype=np.int64
    )

    rng.shuffle(
        selected_indices
    )

    return (
        X[selected_indices],
        y[selected_indices],
        ids[selected_indices]
    )


# ============================================================
# ROBUST FEATURE NORMALIZATION
# ============================================================

def normalize_features(
    X
):

    print(
        "\nNormalizing features..."
    )

    # --------------------------------------------------------
    # X shape:
    #
    # (samples, window, features)
    #
    # Flatten samples + time so that
    # statistics are calculated per feature.
    # --------------------------------------------------------

    flat = X.reshape(
        -1,
        X.shape[-1]
    )

    # --------------------------------------------------------
    # Replace invalid values
    # --------------------------------------------------------

    flat = np.nan_to_num(
        flat,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # --------------------------------------------------------
    # Calculate mean/std
    # --------------------------------------------------------

    feature_mean = np.mean(
        flat,
        axis=0
    )

    feature_std = np.std(
        flat,
        axis=0
    )

    # --------------------------------------------------------
    # Prevent division by zero
    # --------------------------------------------------------

    feature_std[
        feature_std < 1e-8
    ] = 1.0

    # --------------------------------------------------------
    # Standardization
    #
    # z = (x - mean) / std
    # --------------------------------------------------------

    normalized = (
        flat
        - feature_mean
    ) / feature_std

    # --------------------------------------------------------
    # Safety cleanup
    # --------------------------------------------------------

    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    normalized = normalized.reshape(
        X.shape
    )

    normalized = normalized.astype(
        np.float32
    )

    print(
        "Normalization completed."
    )

    print(
        "Before normalization:"
    )

    print(
        f"  Min: {np.min(X):.6f}"
    )

    print(
        f"  Max: {np.max(X):.6f}"
    )

    print(
        "\nAfter normalization:"
    )

    print(
        f"  Min: {np.min(normalized):.6f}"
    )

    print(
        f"  Max: {np.max(normalized):.6f}"
    )

    print(
        f"  Mean: {np.mean(normalized):.6f}"
    )

    print(
        f"  Std: {np.std(normalized):.6f}"
    )

    return (
        normalized,
        feature_mean.astype(np.float32),
        feature_std.astype(np.float32)
    )


# ============================================================
# SAVE SCALER
# ============================================================

def save_scaler(
    feature_mean,
    feature_std
):

    np.save(
        SCALER_MEAN_PATH,
        feature_mean
    )

    np.save(
        SCALER_STD_PATH,
        feature_std
    )

    with open(
        FEATURE_NAMES_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for feature in FEATURE_COLUMNS:

            file.write(
                feature + "\n"
            )

    print(
        "\nScaler files saved:"
    )

    print(
        SCALER_MEAN_PATH
    )

    print(
        SCALER_STD_PATH
    )

    print(
        FEATURE_NAMES_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "IEEE PHM 2012 SEQUENCE CREATION"
    )

    print(
        "NORMALIZED + BALANCED"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print(
        "\nLoading:"
    )

    print(
        INPUT_PATH
    )

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"\nFeature file not found:\n"
            f"{INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH
    )

    print(
        "\nData shape:",
        df.shape
    )

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    required_columns = [
        "bearing",
        "measurement",
        "RUL"
    ] + FEATURE_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing columns:\n"
            + "\n".join(
                missing_columns
            )
        )

    print(
        "Bearings:",
        df["bearing"].nunique()
    )

    print(
        "Features:",
        len(FEATURE_COLUMNS)
    )

    # --------------------------------------------------------
    # Clean feature values
    # --------------------------------------------------------

    df[FEATURE_COLUMNS] = (
        df[FEATURE_COLUMNS]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    df[FEATURE_COLUMNS] = (
        df[FEATURE_COLUMNS]
        .replace(
            [
                np.inf,
                -np.inf
            ],
            np.nan
        )
    )

    df[FEATURE_COLUMNS] = (
        df[FEATURE_COLUMNS]
        .fillna(0.0)
    )

    # --------------------------------------------------------
    # RUL
    # --------------------------------------------------------

    df["RUL"] = (
        pd.to_numeric(
            df["RUL"],
            errors="coerce"
        )
        .fillna(0.0)
        .clip(
            lower=0,
            upper=RUL_CAP
        )
    )

    print(
        "\nRUL cap:",
        RUL_CAP
    )

    print(
        "RUL range after cap:",
        df["RUL"].min(),
        "to",
        df["RUL"].max()
    )

    # --------------------------------------------------------
    # Create sequences
    # --------------------------------------------------------

    X, y, ids = create_sequences(
        df
    )

    if len(X) == 0:

        raise ValueError(
            "No sequences were created."
        )

    print(
        "\nOriginal sequence shape:",
        X.shape
    )

    print(
        "Original target shape:",
        y.shape
    )

    # --------------------------------------------------------
    # Balance
    # --------------------------------------------------------

    (
        X_balanced,
        y_balanced,
        ids_balanced
    ) = balance_data(
        X,
        y,
        ids
    )

    print(
        "\nBalanced sequence shape:",
        X_balanced.shape
    )

    print(
        "Balanced target shape:",
        y_balanced.shape
    )

    print(
        "Number of bearings:",
        len(
            np.unique(
                ids_balanced
            )
        )
    )

    # --------------------------------------------------------
    # Normalize AFTER balancing
    # --------------------------------------------------------

    (
        X_normalized,
        feature_mean,
        feature_std
    ) = normalize_features(
        X_balanced
    )

    # --------------------------------------------------------
    # Save scaler
    # --------------------------------------------------------

    save_scaler(
        feature_mean,
        feature_std
    )

    # --------------------------------------------------------
    # Save sequences
    # --------------------------------------------------------

    np.save(
        X_PATH,
        X_normalized
    )

    np.save(
        Y_PATH,
        y_balanced
    )

    np.save(
        IDS_PATH,
        ids_balanced
    )

    # --------------------------------------------------------
    # Distribution file
    # --------------------------------------------------------

    distribution_df = pd.DataFrame(
        {
            "bearing": ids_balanced,
            "RUL": y_balanced
        }
    )

    distribution_df.to_csv(
        DISTRIBUTION_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "FILES SAVED"
    )

    print(
        "=" * 70
    )

    print(
        X_PATH
    )

    print(
        Y_PATH
    )

    print(
        IDS_PATH
    )

    print(
        DISTRIBUTION_PATH
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL DATASET SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        "\nX shape:",
        X_normalized.shape
    )

    print(
        "Y shape:",
        y_balanced.shape
    )

    print(
        "Feature count:",
        X_normalized.shape[-1]
    )

    print(
        "Window size:",
        X_normalized.shape[1]
    )

    print(
        "X minimum:",
        X_normalized.min()
    )

    print(
        "X maximum:",
        X_normalized.max()
    )

    print(
        "X mean:",
        X_normalized.mean()
    )

    print(
        "X std:",
        X_normalized.std()
    )

    print(
        "\nY minimum:",
        y_balanced.min()
    )

    print(
        "Y maximum:",
        y_balanced.max()
    )

    print(
        "\nRUL distribution:"
    )

    print(
        pd.Series(
            y_balanced
        )
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nBearing distribution:"
    )

    print(
        pd.Series(
            ids_balanced
        )
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "SEQUENCE CREATION COMPLETED"
    )

    print(
        "=" * 70
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()