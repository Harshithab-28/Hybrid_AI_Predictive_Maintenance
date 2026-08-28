from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 30
RUL_CAP = 125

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
    "y_kurtosis",
]


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path(
    "data/processed/ieee"
)

OUTPUT_DIR = Path(
    "data/sequences/ieee_balanced"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# RUL RANGE
# ============================================================

def get_rul_range(rul):

    if rul <= 20:
        return "0-20"

    elif rul <= 50:
        return "21-50"

    elif rul <= 100:
        return "51-100"

    elif rul < RUL_CAP:
        return "101-124"

    else:
        return "125"


# ============================================================
# CREATE ALL SLIDING-WINDOW SEQUENCES
# ============================================================

def create_all_sequences(df):

    X = []
    y = []
    bearing_ids = []

    # --------------------------------------------------------
    # Process every bearing independently
    # --------------------------------------------------------

    for bearing, bearing_df in df.groupby("bearing"):

        bearing_df = (
            bearing_df
            .sort_values("measurement")
            .reset_index(drop=True)
        )

        feature_data = (
            bearing_df[FEATURE_COLUMNS]
            .values
            .astype(np.float32)
        )

        rul_data = (
            bearing_df["RUL"]
            .values
            .astype(np.float32)
        )

        # ----------------------------------------------------
        # Sliding windows
        # ----------------------------------------------------

        number_of_windows = (
            len(bearing_df) - WINDOW_SIZE + 1
        )

        if number_of_windows <= 0:

            print(
                f"\nWARNING: {bearing} has only "
                f"{len(bearing_df)} rows. "
                f"Skipping this bearing."
            )

            continue

        bearing_X = []
        bearing_y = []

        for i in range(
            number_of_windows
        ):

            window = feature_data[
                i:i + WINDOW_SIZE
            ]

            # Target = RUL at final timestep
            target = rul_data[
                i + WINDOW_SIZE - 1
            ]

            bearing_X.append(
                window
            )

            bearing_y.append(
                target
            )

        bearing_X = np.asarray(
            bearing_X,
            dtype=np.float32
        )

        bearing_y = np.asarray(
            bearing_y,
            dtype=np.float32
        )

        # ----------------------------------------------------
        # Add to global arrays
        # ----------------------------------------------------

        X.extend(
            bearing_X
        )

        y.extend(
            bearing_y
        )

        bearing_ids.extend(
            [bearing] * len(bearing_y)
        )

        # ----------------------------------------------------
        # Bearing information
        # ----------------------------------------------------

        print(
            f"\n{bearing}:"
        )

        print(
            f"  Rows              : "
            f"{len(bearing_df)}"
        )

        print(
            f"  Windows           : "
            f"{len(bearing_y)}"
        )

        print(
            f"  RUL minimum       : "
            f"{bearing_y.min():.0f}"
        )

        print(
            f"  RUL maximum       : "
            f"{bearing_y.max():.0f}"
        )

    # --------------------------------------------------------
    # Convert to NumPy
    # --------------------------------------------------------

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    bearing_ids = np.asarray(
        bearing_ids
    )

    return (
        X,
        y,
        bearing_ids
    )


# ============================================================
# BALANCE TRAINING DATA
# ============================================================

def balance_training_data(
    X,
    y,
    bearing_ids
):

    # --------------------------------------------------------
    # Define RUL ranges
    # --------------------------------------------------------

    ranges = {

        "0-20": (
            y >= 0
        ) & (
            y <= 20
        ),

        "21-50": (
            y > 20
        ) & (
            y <= 50
        ),

        "51-100": (
            y > 50
        ) & (
            y <= 100
        ),

        "101-124": (
            y > 100
        ) & (
            y < RUL_CAP
        ),

        "125": (
            y == RUL_CAP
        )
    }

    # --------------------------------------------------------
    # Original distribution
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "ORIGINAL TRAINING DISTRIBUTION"
    )

    print(
        "=" * 70
    )

    counts = {}

    for name, mask in ranges.items():

        count = int(
            np.sum(mask)
        )

        counts[name] = count

        print(
            f"{name:10s}: {count}"
        )

    # --------------------------------------------------------
    # Check whether all ranges contain samples
    # --------------------------------------------------------

    non_zero_counts = [
        value
        for value in counts.values()
        if value > 0
    ]

    if not non_zero_counts:

        raise ValueError(
            "No training sequences were created."
        )

    # --------------------------------------------------------
    # Target number of samples
    #
    # Maximum 1000 samples per range.
    # --------------------------------------------------------

    target_count = min(
        max(non_zero_counts),
        1000
    )

    print(
        f"\nTarget samples per RUL range: "
        f"{target_count}"
    )

    # --------------------------------------------------------
    # Sample each RUL range
    # --------------------------------------------------------

    selected_indices = []

    rng = np.random.default_rng(
        42
    )

    for name, mask in ranges.items():

        indices = np.where(
            mask
        )[0]

        if len(indices) == 0:

            print(
                f"\nWARNING: "
                f"No samples found for "
                f"RUL range {name}."
            )

            continue

        # ----------------------------------------------------
        # Undersample majority range
        # ----------------------------------------------------

        if len(indices) > target_count:

            selected = rng.choice(
                indices,
                size=target_count,
                replace=False
            )

            print(
                f"{name:10s}: "
                f"{len(indices)} -> "
                f"{target_count} "
                f"(undersampled)"
            )

        # ----------------------------------------------------
        # Oversample minority range
        # ----------------------------------------------------

        elif len(indices) < target_count:

            selected = rng.choice(
                indices,
                size=target_count,
                replace=True
            )

            print(
                f"{name:10s}: "
                f"{len(indices)} -> "
                f"{target_count} "
                f"(oversampled)"
            )

        # ----------------------------------------------------
        # Already balanced
        # ----------------------------------------------------

        else:

            selected = indices

            print(
                f"{name:10s}: "
                f"{len(indices)} -> "
                f"{target_count} "
                f"(unchanged)"
            )

        selected_indices.extend(
            selected.tolist()
        )

    # --------------------------------------------------------
    # Convert indices
    # --------------------------------------------------------

    selected_indices = np.asarray(
        selected_indices,
        dtype=np.int64
    )

    # --------------------------------------------------------
    # Shuffle final dataset
    # --------------------------------------------------------

    rng.shuffle(
        selected_indices
    )

    # --------------------------------------------------------
    # Create balanced arrays
    # --------------------------------------------------------

    X_balanced = X[
        selected_indices
    ]

    y_balanced = y[
        selected_indices
    ]

    ids_balanced = bearing_ids[
        selected_indices
    ]

    return (
        X_balanced,
        y_balanced,
        ids_balanced
    )


# ============================================================
# PRINT DISTRIBUTION
# ============================================================

def print_distribution(
    y,
    title
):

    print(
        "\n" + "=" * 70
    )

    print(
        title
    )

    print(
        "=" * 70
    )

    count_0_20 = np.sum(
        (y >= 0) &
        (y <= 20)
    )

    count_21_50 = np.sum(
        (y > 20) &
        (y <= 50)
    )

    count_51_100 = np.sum(
        (y > 50) &
        (y <= 100)
    )

    count_101_124 = np.sum(
        (y > 100) &
        (y < RUL_CAP)
    )

    count_125 = np.sum(
        y == RUL_CAP
    )

    print(
        "0-20    :",
        count_0_20
    )

    print(
        "21-50   :",
        count_21_50
    )

    print(
        "51-100  :",
        count_51_100
    )

    print(
        "101-124 :",
        count_101_124
    )

    print(
        "125     :",
        count_125
    )

    print(
        "Total   :",
        len(y)
    )

    # --------------------------------------------------------
    # Additional statistics
    # --------------------------------------------------------

    if len(y) > 0:

        print(
            "\nMinimum RUL:",
            y.min()
        )

        print(
            "Maximum RUL:",
            y.max()
        )

        print(
            "Mean RUL   :",
            f"{y.mean():.4f}"
        )

        print(
            "Std RUL    :",
            f"{y.std():.4f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "IEEE PHM 2012 BALANCED TRAINING SEQUENCES"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Training file
    #
    # IMPORTANT:
    # Your project contains train.csv, not
    # train_normalized.csv.
    # --------------------------------------------------------

    train_path = (
        DATA_DIR /
        "train.csv"
    )

    print(
        "\nLoading:",
        train_path
    )

    # --------------------------------------------------------
    # Check file
    # --------------------------------------------------------

    if not train_path.exists():

        raise FileNotFoundError(
            f"\nTraining file not found:\n"
            f"{train_path.resolve()}"
        )

    # --------------------------------------------------------
    # Load dataframe
    # --------------------------------------------------------

    df = pd.read_csv(
        train_path
    )

    print(
        "\nTraining dataframe:",
        df.shape
    )

    # --------------------------------------------------------
    # Print columns
    # --------------------------------------------------------

    print(
        "\nAvailable columns:"
    )

    print(
        list(df.columns)
    )

    # --------------------------------------------------------
    # Check required columns
    # --------------------------------------------------------

    required_columns = (
        ["bearing", "measurement", "RUL"]
        + FEATURE_COLUMNS
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "\nMissing required columns:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )

    print(
        "\n✓ All required columns found."
    )

    # --------------------------------------------------------
    # Check RUL
    # --------------------------------------------------------

    print(
        "\nOriginal RUL statistics:"
    )

    print(
        "Minimum:",
        df["RUL"].min()
    )

    print(
        "Maximum:",
        df["RUL"].max()
    )

    print(
        "Mean   :",
        f"{df['RUL'].mean():.4f}"
    )

    # --------------------------------------------------------
    # Verify RUL cap
    # --------------------------------------------------------

    if df["RUL"].max() > RUL_CAP:

        print(
            "\nWARNING:"
        )

        print(
            f"RUL values greater than "
            f"{RUL_CAP} detected."
        )

        print(
            "Applying RUL cap..."
        )

        df["RUL"] = np.minimum(
            df["RUL"].values,
            RUL_CAP
        )

    else:

        print(
            f"\n✓ RUL maximum is within "
            f"the {RUL_CAP} cap."
        )

    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    missing_values = (
        df[
            required_columns
        ]
        .isnull()
        .sum()
        .sum()
    )

    if missing_values > 0:

        raise ValueError(
            f"\nFound {missing_values} "
            f"missing values in required columns."
        )

    print(
        "✓ No missing values in required columns."
    )

    # --------------------------------------------------------
    # Create sliding windows
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "CREATING SLIDING WINDOWS"
    )

    print(
        "=" * 70
    )

    print(
        f"\nWindow size: {WINDOW_SIZE}"
    )

    print(
        f"Number of features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    print(
        "\nCreating sliding windows..."
    )

    X, y, bearing_ids = (
        create_all_sequences(
            df
        )
    )

    # --------------------------------------------------------
    # Check sequence creation
    # --------------------------------------------------------

    if len(X) == 0:

        raise ValueError(
            "\nNo sequences were created."
        )

    print(
        "\n" + "=" * 70
    )

    print(
        "SEQUENCE CREATION RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        "\nOriginal sequence shape:",
        X.shape
    )

    print(
        "Original target shape  :",
        y.shape
    )

    print(
        "Bearing ID shape       :",
        bearing_ids.shape
    )

    print(
        "\nExpected input shape:"
    )

    print(
        f"(samples, {WINDOW_SIZE}, "
        f"{len(FEATURE_COLUMNS)})"
    )

    # --------------------------------------------------------
    # Print original distribution
    # --------------------------------------------------------

    print_distribution(
        y,
        "ALL TRAINING SEQUENCES"
    )

    # --------------------------------------------------------
    # Balance
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "BALANCING TRAINING DATA"
    )

    print(
        "=" * 70
    )

    (
        X_balanced,
        y_balanced,
        ids_balanced
    ) = balance_training_data(
        X,
        y,
        bearing_ids
    )

    # --------------------------------------------------------
    # Final distribution
    # --------------------------------------------------------

    print_distribution(
        y_balanced,
        "BALANCED TRAINING SEQUENCES"
    )

    # --------------------------------------------------------
    # Verify balanced shape
    # --------------------------------------------------------

    expected_features = len(
        FEATURE_COLUMNS
    )

    if X_balanced.ndim != 3:

        raise ValueError(
            f"Invalid X shape: "
            f"{X_balanced.shape}"
        )

    if X_balanced.shape[1] != WINDOW_SIZE:

        raise ValueError(
            f"Invalid window size: "
            f"{X_balanced.shape}"
        )

    if X_balanced.shape[2] != expected_features:

        raise ValueError(
            f"Invalid feature count: "
            f"{X_balanced.shape}"
        )

    if len(X_balanced) != len(y_balanced):

        raise ValueError(
            "X and y sample counts do not match."
        )

    if len(X_balanced) != len(ids_balanced):

        raise ValueError(
            "X and bearing ID counts do not match."
        )

    print(
        "\n✓ Balanced sequence dimensions are valid."
    )

    # --------------------------------------------------------
    # Save X
    # --------------------------------------------------------

    X_PATH = (
        OUTPUT_DIR /
        "X_train.npy"
    )

    Y_PATH = (
        OUTPUT_DIR /
        "y_train.npy"
    )

    IDS_PATH = (
        OUTPUT_DIR /
        "train_bearing_ids.npy"
    )

    np.save(
        X_PATH,
        X_balanced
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
    # Save distribution CSV
    # --------------------------------------------------------

    distribution_df = pd.DataFrame(
        {
            "RUL": y_balanced,
            "bearing": ids_balanced,
            "RUL_range": [
                get_rul_range(rul)
                for rul in y_balanced
            ]
        }
    )

    distribution_path = (
        OUTPUT_DIR /
        "balanced_training_distribution.csv"
    )

    distribution_df.to_csv(
        distribution_path,
        index=False
    )

    # --------------------------------------------------------
    # Final output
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
        "\n✓ X_train.npy:"
    )

    print(
        X_PATH.resolve()
    )

    print(
        "\n✓ y_train.npy:"
    )

    print(
        Y_PATH.resolve()
    )

    print(
        "\n✓ train_bearing_ids.npy:"
    )

    print(
        IDS_PATH.resolve()
    )

    print(
        "\n✓ balanced_training_distribution.csv:"
    )

    print(
        distribution_path.resolve()
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL DATASET INFORMATION"
    )

    print(
        "=" * 70
    )

    print(
        "\nFinal X shape:",
        X_balanced.shape
    )

    print(
        "Final y shape:",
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

    print(
        "Number of features:",
        X_balanced.shape[2]
    )

    print(
        "Window size:",
        X_balanced.shape[1]
    )

    print(
        "\n✓ Balanced training sequence "
        "creation completed successfully!"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()