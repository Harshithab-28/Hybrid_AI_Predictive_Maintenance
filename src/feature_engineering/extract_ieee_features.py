import os
import glob
import numpy as np
import pandas as pd


# ============================================================
# IEEE PHM 2012 FEATURE EXTRACTION
# FULL / UNCAPPED RUL
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)


# ============================================================
# DATASET PATH
# ============================================================

DATASET_ROOT = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "ieee_phm_2012",
    "Learning_set"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed"
)


OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "ieee_features.csv"
)


# ============================================================
# BEARINGS
# ============================================================

BEARINGS = [
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",
    "Bearing3_1",
    "Bearing3_2"
]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(signal):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    signal = signal[
        np.isfinite(signal)
    ]

    if len(signal) == 0:

        return {
            "mean": 0.0,
            "std": 0.0,
            "rms": 0.0,
            "min": 0.0,
            "max": 0.0,
            "peak_to_peak": 0.0,
            "abs_mean": 0.0,
            "crest_factor": 0.0,
            "skewness": 0.0,
            "kurtosis": 0.0
        }

    # --------------------------------------------------------
    # Basic statistics
    # --------------------------------------------------------

    mean_value = np.mean(signal)

    std_value = np.std(signal)

    rms_value = np.sqrt(
        np.mean(signal ** 2)
    )

    min_value = np.min(signal)

    max_value = np.max(signal)

    peak_to_peak = (
        max_value -
        min_value
    )

    abs_mean = np.mean(
        np.abs(signal)
    )

    # --------------------------------------------------------
    # Crest factor
    # --------------------------------------------------------

    if rms_value > 1e-12:

        crest_factor = (
            np.max(
                np.abs(signal)
            )
            / rms_value
        )

    else:

        crest_factor = 0.0

    # --------------------------------------------------------
    # Skewness and kurtosis
    # --------------------------------------------------------

    if std_value > 1e-12:

        normalized = (
            signal - mean_value
        ) / std_value

        skewness = np.mean(
            normalized ** 3
        )

        kurtosis = np.mean(
            normalized ** 4
        )

    else:

        skewness = 0.0

        kurtosis = 0.0

    return {

        "mean": float(mean_value),

        "std": float(std_value),

        "rms": float(rms_value),

        "min": float(min_value),

        "max": float(max_value),

        "peak_to_peak": float(
            peak_to_peak
        ),

        "abs_mean": float(
            abs_mean
        ),

        "crest_factor": float(
            crest_factor
        ),

        "skewness": float(
            skewness
        ),

        "kurtosis": float(
            kurtosis
        )
    }


# ============================================================
# READ IEEE PHM ACCELERATION FILE
# ============================================================

def read_acc_file(file_path):

    try:

        # ----------------------------------------------------
        # IEEE PHM files are CSV files without a header
        # ----------------------------------------------------

        data = pd.read_csv(
            file_path,
            header=None
        )

        # ----------------------------------------------------
        # Convert everything to numeric
        # ----------------------------------------------------

        data = data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # ----------------------------------------------------
        # Remove completely empty rows
        # ----------------------------------------------------

        data = data.dropna(
            axis=0,
            how="all"
        )

        # ----------------------------------------------------
        # Remove completely empty columns
        # ----------------------------------------------------

        data = data.dropna(
            axis=1,
            how="all"
        )

        # ----------------------------------------------------
        # IEEE PHM 2012 acceleration format
        #
        # Example:
        #
        # 8,33,1,378160.0,0.092,0.044
        #
        # col 0 = metadata
        # col 1 = metadata
        # col 2 = measurement metadata
        # col 3 = timestamp
        # col 4 = X acceleration
        # col 5 = Y acceleration
        #
        # Therefore:
        #
        # X = second-last column
        # Y = last column
        # ----------------------------------------------------

        if data.shape[1] < 6:

            print(
                f"WARNING: Unexpected IEEE PHM "
                f"file format ({data.shape[1]} columns): "
                f"{file_path}"
            )

            return None

        x_signal = (
            data.iloc[:, -2]
            .dropna()
            .to_numpy(
                dtype=np.float64
            )
        )

        y_signal = (
            data.iloc[:, -1]
            .dropna()
            .to_numpy(
                dtype=np.float64
            )
        )

        # ----------------------------------------------------
        # Validate
        # ----------------------------------------------------

        if (
            len(x_signal) == 0 or
            len(y_signal) == 0
        ):

            print(
                f"WARNING: Empty acceleration "
                f"signal: {file_path}"
            )

            return None

        return (
            x_signal,
            y_signal
        )

    except Exception as e:

        print(
            f"WARNING: Could not read "
            f"{file_path}: {e}"
        )

        return None


# ============================================================
# SORT ACC FILES NUMERICALLY
# ============================================================

def get_acc_files(bearing_path):

    files = glob.glob(
        os.path.join(
            bearing_path,
            "acc_*.csv"
        )
    )

    def measurement_number(path):

        filename = os.path.basename(
            path
        )

        try:

            number = (
                os.path.splitext(
                    filename
                )[0]
                .split("_")[-1]
            )

            return int(number)

        except Exception:

            return 0

    return sorted(
        files,
        key=measurement_number
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("IEEE PHM 2012 FEATURE EXTRACTION")
    print("CORRECT X/Y ACCELERATION COLUMNS")
    print("FULL / UNCAPPED RUL")
    print("=" * 70)

    print("\nDataset root:")
    print(DATASET_ROOT)

    print("\nOutput:")
    print(OUTPUT_FILE)

    # ========================================================
    # CHECK DATASET
    # ========================================================

    if not os.path.isdir(
        DATASET_ROOT
    ):

        raise FileNotFoundError(
            "\nDataset directory not found:\n"
            f"{DATASET_ROOT}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # ========================================================
    # FIND AVAILABLE BEARINGS
    # ========================================================

    available_bearings = []

    print("\nChecking bearings...")

    for bearing in BEARINGS:

        bearing_path = os.path.join(
            DATASET_ROOT,
            bearing
        )

        if not os.path.isdir(
            bearing_path
        ):

            print(
                f"✗ Missing: {bearing}"
            )

            continue

        files = get_acc_files(
            bearing_path
        )

        print(
            f"✓ {bearing}: "
            f"{len(files)} measurements"
        )

        if len(files) > 0:

            available_bearings.append(
                bearing
            )

    if not available_bearings:

        raise RuntimeError(
            "No IEEE PHM bearings found."
        )

    # ========================================================
    # FEATURE EXTRACTION
    # ========================================================

    all_rows = []

    print("\n" + "=" * 70)
    print("EXTRACTING FEATURES")
    print("=" * 70)

    for bearing in available_bearings:

        bearing_path = os.path.join(
            DATASET_ROOT,
            bearing
        )

        files = get_acc_files(
            bearing_path
        )

        total_measurements = len(
            files
        )

        print(
            f"\nProcessing {bearing}"
        )

        print(
            f"Measurements: "
            f"{total_measurements}"
        )

        # ----------------------------------------------------
        # Process every measurement
        # ----------------------------------------------------

        for index, file_path in enumerate(
            files
        ):

            measurement = index + 1

            # ------------------------------------------------
            # FULL RUL
            #
            # First measurement:
            # total_measurements - 1
            #
            # Last measurement:
            # 0
            # ------------------------------------------------

            rul = (
                total_measurements -
                measurement
            )

            # ------------------------------------------------
            # Read X/Y acceleration
            # ------------------------------------------------

            result = read_acc_file(
                file_path
            )

            if result is None:

                continue

            x_signal, y_signal = result

            # ------------------------------------------------
            # Extract X features
            # ------------------------------------------------

            x = extract_features(
                x_signal
            )

            # ------------------------------------------------
            # Extract Y features
            # ------------------------------------------------

            y = extract_features(
                y_signal
            )

            # ------------------------------------------------
            # Create row
            # ------------------------------------------------

            row = {

                "bearing":
                    bearing,

                "measurement":
                    measurement,

                "RUL":
                    float(rul),

                # ==================================================
                # X AXIS
                # ==================================================

                "x_mean":
                    x["mean"],

                "x_std":
                    x["std"],

                "x_rms":
                    x["rms"],

                "x_min":
                    x["min"],

                "x_max":
                    x["max"],

                "x_peak_to_peak":
                    x["peak_to_peak"],

                "x_abs_mean":
                    x["abs_mean"],

                "x_crest_factor":
                    x["crest_factor"],

                "x_skewness":
                    x["skewness"],

                "x_kurtosis":
                    x["kurtosis"],

                # ==================================================
                # Y AXIS
                # ==================================================

                "y_mean":
                    y["mean"],

                "y_std":
                    y["std"],

                "y_rms":
                    y["rms"],

                "y_min":
                    y["min"],

                "y_max":
                    y["max"],

                "y_peak_to_peak":
                    y["peak_to_peak"],

                "y_abs_mean":
                    y["abs_mean"],

                "y_crest_factor":
                    y["crest_factor"],

                "y_skewness":
                    y["skewness"],

                "y_kurtosis":
                    y["kurtosis"]
            }

            all_rows.append(
                row
            )

        print(
            f"✓ Completed {bearing}"
        )

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    if not all_rows:

        raise RuntimeError(
            "No feature rows were generated."
        )

    df = pd.DataFrame(
        all_rows
    )

    # ========================================================
    # SORT
    # ========================================================

    df = df.sort_values(
        [
            "bearing",
            "measurement"
        ]
    ).reset_index(
        drop=True
    )

    # ========================================================
    # FEATURE COLUMNS
    # ========================================================

    feature_columns = [

        column

        for column in df.columns

        if (
            column.startswith("x_")
            or
            column.startswith("y_")
        )
    ]

    # ========================================================
    # REMOVE INVALID VALUES
    # ========================================================

    df[feature_columns] = (
        df[feature_columns]
        .replace(
            [
                np.inf,
                -np.inf
            ],
            np.nan
        )
    )

    df[feature_columns] = (
        df[feature_columns]
        .fillna(0.0)
    )

    # ========================================================
    # SAVE
    # ========================================================

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 70)

    print(
        f"\nRows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print(
        f"Features: {len(feature_columns)}"
    )

    print("\nFeature columns:")

    for column in feature_columns:

        print(
            f"  {column}"
        )

    print("\nBearing distribution:")

    print(
        df["bearing"]
        .value_counts()
        .sort_index()
    )

    print("\nRUL by bearing:")

    print(
        df.groupby(
            "bearing"
        )["RUL"].agg(
            [
                "min",
                "max",
                "count",
                "mean"
            ]
        )
    )

    print("\nOverall RUL:")

    print(
        df["RUL"].describe()
    )

    print("\nFeature statistics:")

    print(
        df[
            feature_columns
        ]
        .describe()
        .T[
            [
                "min",
                "max",
                "mean",
                "std"
            ]
        ]
        .to_string()
    )

    print("\nSaved:")

    print(
        OUTPUT_FILE
    )

    print("\n" + "=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()