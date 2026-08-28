from pathlib import Path
import io
import sys
import hashlib
import traceback

import numpy as np
import pandas as pd
import tensorflow as tf
import shap

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# MODEL CUSTOM CLASSES
# ============================================================

from models.hybrid_transformer_bilstm import (
    PositionalEncoding,
    TransformerEncoder,
    AttentionPooling,
)


# ============================================================
# MODEL PATH
# ============================================================

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
    / "hybrid_transformer_bilstm_ieee_improved_v4.keras"
)


# ============================================================
# FEATURE STATISTICS
# ============================================================

FEATURE_MEAN_PATH = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
    / "feature_mean.npy"
)

FEATURE_STD_PATH = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
    / "feature_std.npy"
)


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 30
NUM_FEATURES = 20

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
# RUL TRANSFORMATION
# ============================================================

# Must match training.
TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="7.0.0",
    description=(
        "Dynamic IEEE PHM 2012 RUL prediction "
        "using Hybrid Transformer-BiLSTM V4."
    ),
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# GLOBALS
# ============================================================

model = None
FEATURE_MEAN = None
FEATURE_STD = None

LAST_RESULT = None
LAST_X = None
LAST_FEATURE_DF = None
LAST_RAW_DF = None


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def load_resources():

    global model
    global FEATURE_MEAN
    global FEATURE_STD

    print()
    print("=" * 80)
    print("STARTING PREDICTIVE MAINTENANCE API V7")
    print("=" * 80)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nMODEL PATH:")
    print(MODEL_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    custom_objects = {
        "PositionalEncoding": PositionalEncoding,
        "TransformerEncoder": TransformerEncoder,
        "AttentionPooling": AttentionPooling,
    }

    print("\nLoading model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=custom_objects,
        compile=False,
    )

    print("Model loaded successfully.")
    print("Input shape :", model.input_shape)
    print("Output shape:", model.output_shape)

    # --------------------------------------------------------
    # MODEL INPUT VALIDATION
    # --------------------------------------------------------

    try:
        model_window = int(model.input_shape[1])
        model_features = int(model.input_shape[2])
    except Exception as e:
        raise ValueError(
            f"Could not determine model input shape: "
            f"{model.input_shape}"
        ) from e

    if model_window != WINDOW_SIZE:
        raise ValueError(
            f"Model expects window size {model_window}, "
            f"but API uses {WINDOW_SIZE}."
        )

    if model_features != NUM_FEATURES:
        raise ValueError(
            f"Model expects {model_features} features, "
            f"but API uses {NUM_FEATURES}."
        )

    # --------------------------------------------------------
    # FEATURE MEAN
    # --------------------------------------------------------

    print("\nFEATURE MEAN:")
    print(FEATURE_MEAN_PATH)

    if not FEATURE_MEAN_PATH.exists():
        raise FileNotFoundError(
            f"Feature mean not found:\n{FEATURE_MEAN_PATH}"
        )

    FEATURE_MEAN = np.load(
        FEATURE_MEAN_PATH
    ).astype(np.float32)

    # --------------------------------------------------------
    # FEATURE STD
    # --------------------------------------------------------

    print("\nFEATURE STD:")
    print(FEATURE_STD_PATH)

    if not FEATURE_STD_PATH.exists():
        raise FileNotFoundError(
            f"Feature std not found:\n{FEATURE_STD_PATH}"
        )

    FEATURE_STD = np.load(
        FEATURE_STD_PATH
    ).astype(np.float32)

    # --------------------------------------------------------
    # VALIDATE STATISTICS
    # --------------------------------------------------------

    if FEATURE_MEAN.shape != (NUM_FEATURES,):
        raise ValueError(
            f"feature_mean shape is {FEATURE_MEAN.shape}; "
            f"expected ({NUM_FEATURES},)."
        )

    if FEATURE_STD.shape != (NUM_FEATURES,):
        raise ValueError(
            f"feature_std shape is {FEATURE_STD.shape}; "
            f"expected ({NUM_FEATURES},)."
        )

    if not np.isfinite(FEATURE_MEAN).all():
        raise ValueError(
            "feature_mean contains NaN or Inf."
        )

    if not np.isfinite(FEATURE_STD).all():
        raise ValueError(
            "feature_std contains NaN or Inf."
        )

    if np.any(FEATURE_STD <= 0):
        raise ValueError(
            "feature_std contains zero or negative values."
        )

    print("\nFeature statistics loaded successfully.")

    print("Mean shape    :", FEATURE_MEAN.shape)
    print("Std shape     :", FEATURE_STD.shape)
    print("TRAIN_RUL_MAX :", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX   :", LOG_RUL_MAX)

    print()
    print("=" * 80)
    print("API READY")
    print("=" * 80)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "running",
        "version": "7.0.0",
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "features": NUM_FEATURES,
        "dynamic_prediction": True,
        "shap_available": True,
        "uncertainty_available": True,
        "normalization": "feature_mean.npy + feature_std.npy",
        "rul_transformation": (
            "expm1(raw_output * log1p(2773))"
        ),
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "feature_statistics_loaded": (
            FEATURE_MEAN is not None
            and FEATURE_STD is not None
        ),
        "shap_available": True,
        "model": (
            "hybrid_transformer_bilstm_ieee_improved_v4"
        ),
        "input_shape": (
            str(model.input_shape)
            if model is not None
            else None
        ),
    }


# ============================================================
# INFO
# ============================================================

@app.get("/info")
def info():

    return {
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "training_rul_max": TRAIN_RUL_MAX,
        "log_rul_max": LOG_RUL_MAX,
        "feature_mean": str(FEATURE_MEAN_PATH),
        "feature_std": str(FEATURE_STD_PATH),
        "dynamic_csv_prediction": True,
        "shap_available": True,
        "uncertainty_available": True,
        "supported_formats": [
            "engineered 20-feature CSV",
            "raw X/Y CSV",
            "multi-measurement CSV",
            "IEEE PHM 2012 semicolon raw CSV",
            "headerless comma raw X/Y CSV",
        ],
    }


# ============================================================
# STATISTICAL FEATURES
# ============================================================

def calculate_features(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError(
            "No valid sensor values found."
        )

    mean = float(np.mean(values))
    std = float(np.std(values))

    rms = float(
        np.sqrt(np.mean(values ** 2))
    )

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    peak_to_peak = float(
        maximum - minimum
    )

    abs_mean = float(
        np.mean(np.abs(values))
    )

    if rms <= 1e-12:
        crest_factor = 0.0
    else:
        crest_factor = float(
            np.max(np.abs(values)) / rms
        )

    if std <= 1e-12:
        skewness = 0.0
        kurtosis = 0.0

    else:

        centered = values - mean

        skewness = float(
            np.mean(centered ** 3)
            / (std ** 3)
        )

        # Raw fourth standardized moment.
        # This matches the original pipeline.
        kurtosis = float(
            np.mean(centered ** 4)
            / (std ** 4)
        )

    return [
        mean,
        std,
        rms,
        minimum,
        maximum,
        peak_to_peak,
        abs_mean,
        crest_factor,
        skewness,
        kurtosis,
    ]


# ============================================================
# COLUMN NORMALIZATION
# ============================================================

def normalized_column_map(df):

    return {
        str(c).strip().lower(): c
        for c in df.columns
    }


# ============================================================
# ENGINEERED FEATURE CSV
# ============================================================

def is_engineered_feature_csv(df):

    columns = set(
        normalized_column_map(df).keys()
    )

    return all(
        feature in columns
        for feature in FEATURE_COLUMNS
    )


def engineered_csv_to_features(df):

    column_map = normalized_column_map(df)

    missing = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in column_map
    ]

    if missing:
        raise ValueError(
            "Engineered CSV is missing features:\n"
            + "\n".join(missing)
        )

    output = pd.DataFrame()

    for feature in FEATURE_COLUMNS:

        source_column = column_map[feature]

        output[feature] = pd.to_numeric(
            df[source_column],
            errors="coerce"
        )

    output = output.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows where ALL features are missing.
    output = output.dropna(
        how="all"
    )

    if output.empty:
        raise ValueError(
            "No valid engineered feature rows."
        )

    # Fill individual missing values.
    for column in FEATURE_COLUMNS:

        if output[column].isna().all():
            output[column] = 0.0

        else:
            output[column] = output[column].fillna(
                output[column].median()
            )

    return output.reset_index(drop=True)


# ============================================================
# X/Y COLUMN DETECTION
# ============================================================

def find_xy_columns(df):

    column_map = normalized_column_map(df)

    x_names = [
        "x",
        "x_axis",
        "xaxis",
        "vibration_x",
        "vibrationx",
        "acc_x",
        "acceleration_x",
        "horizontal",
        "horizontal_vibration",
    ]

    y_names = [
        "y",
        "y_axis",
        "yaxis",
        "vibration_y",
        "vibrationy",
        "acc_y",
        "acceleration_y",
        "vertical",
        "vertical_vibration",
    ]

    x_column = None
    y_column = None

    for name in x_names:

        if name in column_map:
            x_column = column_map[name]
            break

    for name in y_names:

        if name in column_map:
            y_column = column_map[name]
            break

    if x_column is not None and y_column is not None:

        print("Detected X column:", x_column)
        print("Detected Y column:", y_column)

        return x_column, y_column

    raise ValueError(
        "Could not identify named X/Y vibration columns."
    )


# ============================================================
# NUMERIC FALLBACK
# ============================================================

def find_last_two_numeric_columns(df):

    numeric_columns = []

    for column in df.columns:

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        valid_count = int(
            converted.notna().sum()
        )

        if valid_count >= max(
            10,
            int(len(df) * 0.80)
        ):

            numeric_columns.append(
                column
            )

    if len(numeric_columns) < 2:

        raise ValueError(
            "Could not identify at least two numeric "
            "sensor columns."
        )

    return (
        numeric_columns[-2],
        numeric_columns[-1],
    )


# ============================================================
# RAW MEASUREMENT → FEATURE ROW
# ============================================================

def raw_measurement_to_feature_row(
    df,
    x_column=None,
    y_column=None,
):

    if x_column is None or y_column is None:

        try:
            x_column, y_column = find_xy_columns(df)

        except ValueError:

            x_column, y_column = (
                find_last_two_numeric_columns(df)
            )

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    )

    valid = (
        x.notna()
        &
        y.notna()
    )

    x = x[valid].to_numpy(
        dtype=np.float64
    )

    y = y[valid].to_numpy(
        dtype=np.float64
    )

    length = min(
        len(x),
        len(y)
    )

    if length < 10:

        raise ValueError(
            "Not enough paired X/Y sensor samples."
        )

    x = x[:length]
    y = y[:length]

    return (
        calculate_features(x)
        +
        calculate_features(y)
    )


# ============================================================
# RAW SINGLE CSV → 30 FEATURE ROWS
# ============================================================

# ============================================================
# RAW SINGLE CSV → MULTIPLE TEMPORAL FEATURE ROWS
# ============================================================

def raw_single_csv_to_features(
    df,
    x_column=None,
    y_column=None,
):
    """
    Convert a raw X/Y vibration CSV into multiple chronological
    feature rows.

    IMPORTANT:
    WINDOW_SIZE (30) is the model sequence length.
    It must NOT be used to split the complete raw CSV into
    exactly 30 feature rows.

    Instead, the raw signal is divided into smaller chronological
    measurement chunks. Each chunk becomes one 20-feature row.
    The resulting feature rows are then passed to create_sequences(),
    which creates overlapping sequences of 30 rows.
    """

    # --------------------------------------------------------
    # FIND X/Y COLUMNS
    # --------------------------------------------------------

    if x_column is None or y_column is None:

        try:

            x_column, y_column = find_xy_columns(df)

        except ValueError:

            x_column, y_column = find_last_two_numeric_columns(df)

    print(
        "X column:",
        x_column
    )

    print(
        "Y column:",
        y_column
    )

    # --------------------------------------------------------
    # CONVERT X/Y TO NUMERIC
    # --------------------------------------------------------

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    # --------------------------------------------------------
    # KEEP ONLY VALID PAIRED SAMPLES
    # --------------------------------------------------------

    valid = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    print(
        "Valid paired X/Y samples:",
        len(x)
    )

    # --------------------------------------------------------
    # MINIMUM DATA REQUIREMENT
    #
    # We need at least:
    #
    #   WINDOW_SIZE + 1
    #
    # feature rows to obtain more than one sequence.
    #
    # Each raw measurement is represented by a chunk.
    # --------------------------------------------------------

    minimum_measurements = WINDOW_SIZE + 5

    if len(x) < minimum_measurements * 10:

        raise ValueError(
            f"Raw CSV contains only {len(x)} valid paired "
            f"X/Y samples. At least "
            f"{minimum_measurements * 10} samples are required."
        )

    # --------------------------------------------------------
    # DETERMINE CHUNK SIZE
    #
    # IEEE PHM acceleration files normally contain many raw
    # samples per measurement.
    #
    # For uploaded single-measurement files we cannot know the
    # original measurement boundaries, so we construct
    # chronological feature chunks.
    #
    # Target approximately 60 feature rows so that a 30-row
    # sliding window produces many predictions.
    # --------------------------------------------------------

    target_feature_rows = max(
        WINDOW_SIZE * 2,
        60
    )

    chunk_size = max(
        10,
        len(x) // target_feature_rows
    )

    print(
        "Target feature rows:",
        target_feature_rows
    )

    print(
        "Raw samples per feature chunk:",
        chunk_size
    )

    # --------------------------------------------------------
    # CREATE CHRONOLOGICAL FEATURE ROWS
    # --------------------------------------------------------

    rows = []

    start = 0

    while start < len(x):

        end = min(
            start + chunk_size,
            len(x)
        )

        x_chunk = x[start:end]
        y_chunk = y[start:end]

        # Ignore extremely small final chunks.
        if len(x_chunk) >= 10:

            x_features = calculate_features(
                x_chunk
            )

            y_features = calculate_features(
                y_chunk
            )

            row = (
                x_features
                +
                y_features
            )

            rows.append(row)

        start = end

    # --------------------------------------------------------
    # VALIDATE RESULT
    # --------------------------------------------------------

    if len(rows) < WINDOW_SIZE:

        raise ValueError(
            f"Only {len(rows)} feature rows were created. "
            f"At least {WINDOW_SIZE} feature rows are required "
            f"for a model sequence."
        )

    # --------------------------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------------------------

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    # --------------------------------------------------------
    # CLEAN NUMERIC VALUES
    # --------------------------------------------------------

    result = result.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    result = result.fillna(
        0.0
    )

    result = result.astype(
        np.float32
    )

    result = result.reset_index(
        drop=True
    )

    print(
        "Generated feature rows:",
        len(result)
    )

    print(
        "Feature shape:",
        result.shape
    )

    # --------------------------------------------------------
    # SHOW FIRST/LAST ROW FOR DEBUGGING
    # --------------------------------------------------------

    if len(result) > 0:

        print(
            "\nFIRST GENERATED FEATURE ROW:"
        )

        print(
            result.iloc[0].to_dict()
        )

        print(
            "\nLAST GENERATED FEATURE ROW:"
        )

        print(
            result.iloc[-1].to_dict()
        )

    return result

    if x_column is None or y_column is None:

        try:
            x_column, y_column = find_xy_columns(df)

        except ValueError:

            x_column, y_column = (
                find_last_two_numeric_columns(df)
            )

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    valid = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    print(
        "Valid paired X/Y samples:",
        len(x)
    )

    # We need enough raw samples to generate
    # 30 meaningful feature windows.
    minimum_samples = WINDOW_SIZE * 10

    if len(x) < minimum_samples:

        raise ValueError(
            f"Raw CSV contains only {len(x)} valid paired "
            f"X/Y samples. At least {minimum_samples} "
            f"samples are required."
        )

    # --------------------------------------------------------
    # IMPORTANT:
    # Create exactly 30 chronological feature rows.
    # --------------------------------------------------------

    chunks = np.array_split(
        np.arange(len(x)),
        WINDOW_SIZE
    )

    rows = []

    for indices in chunks:

        if len(indices) < 2:
            continue

        x_chunk = x[indices]
        y_chunk = y[indices]

        row = (
            calculate_features(x_chunk)
            +
            calculate_features(y_chunk)
        )

        rows.append(row)

    if len(rows) < WINDOW_SIZE:

        raise ValueError(
            f"Only {len(rows)} feature rows were created. "
            f"Expected {WINDOW_SIZE}."
        )

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    return result.reset_index(drop=True)


# ============================================================
# MULTI-MEASUREMENT CSV
# ============================================================

def detect_measurement_column(df):

    column_map = normalized_column_map(df)

    for name in [
        "measurement",
        "measurement_id",
        "file_id",
        "sample",
        "cycle",
        "measurementid",
    ]:

        if name in column_map:
            return column_map[name]

    return None


def raw_multi_measurement_csv_to_features(df):

    measurement_column = detect_measurement_column(df)

    if measurement_column is None:
        return None

    try:

        x_column, y_column = find_xy_columns(df)

    except ValueError:

        try:

            x_column, y_column = (
                find_last_two_numeric_columns(df)
            )

        except ValueError:

            return None

    rows = []

    grouped = df.groupby(
        measurement_column,
        sort=True
    )

    print(
        "Detected measurement groups:",
        len(grouped)
    )

    for measurement_id, group in grouped:

        try:

            row = raw_measurement_to_feature_row(
                group,
                x_column,
                y_column,
            )

            rows.append(row)

        except Exception as e:

            print(
                f"Skipping measurement {measurement_id}:",
                repr(e)
            )

    if len(rows) == 0:
        return None

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    return result.reset_index(drop=True)


# ============================================================
# CSV TYPE DETECTION
# ============================================================

def looks_like_ieee_semicolon(df):

    if df.shape[1] < 5:
        return False

    numeric_test = df.iloc[:, -2:].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if len(numeric_test) == 0:
        return False

    valid_fraction = (
        numeric_test.notna()
        .all(axis=1)
        .mean()
    )

    return valid_fraction >= 0.90


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(contents):

    """
    Robust CSV reader.

    Supported:

    1. Engineered 20-feature CSV
    2. Header-based X/Y CSV
    3. Multi-measurement CSV
    4. IEEE PHM 2012 semicolon CSV
    5. Headerless comma X/Y CSV

    The function deliberately retries different parsers so
    that the first row of a headerless file is never lost.
    """

    if not contents:
        raise ValueError(
            "Uploaded CSV is empty."
        )

    # ========================================================
    # STEP 1
    # COMMA CSV WITH HEADER
    # ========================================================

    try:

        df_header = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=0,
            engine="python",
        )

        print(
            "\n[CSV CHECK] comma/header"
        )

        print(
            "Shape:",
            df_header.shape
        )

        if not df_header.empty:

            # ------------------------------------------------
            # ENGINEERED FEATURES
            # ------------------------------------------------

            if is_engineered_feature_csv(
                df_header
            ):

                print(
                    "FORMAT: engineered 20-feature CSV"
                )

                features = (
                    engineered_csv_to_features(
                        df_header
                    )
                )

                return (
                    features,
                    len(df_header),
                    "engineered_features",
                    df_header,
                )

            # ------------------------------------------------
            # NAMED X/Y
            # ------------------------------------------------

            try:

                x_column, y_column = (
                    find_xy_columns(
                        df_header
                    )
                )

                measurement_column = (
                    detect_measurement_column(
                        df_header
                    )
                )

                # Multi-measurement has priority.
                if measurement_column is not None:

                    print(
                        "FORMAT: multi-measurement X/Y CSV"
                    )

                    features = (
                        raw_multi_measurement_csv_to_features(
                            df_header
                        )
                    )

                    if (
                        features is not None
                        and len(features) >= WINDOW_SIZE
                    ):

                        return (
                            features,
                            len(df_header),
                            "multi_measurement",
                            df_header,
                        )

                # Otherwise single raw X/Y.
                print(
                    "FORMAT: header-based X/Y CSV"
                )

                features = (
                    raw_single_csv_to_features(
                        df_header,
                        x_column,
                        y_column,
                    )
                )

                return (
                    features,
                    len(df_header),
                    "header_xy",
                    df_header,
                )

            except ValueError:

                print(
                    "No recognized named X/Y columns."
                )

    except Exception as e:

        print(
            "Comma/header parsing failed:",
            repr(e)
        )


    # ========================================================
    # STEP 2
    # IEEE PHM 2012 SEMICOLON
    # ========================================================

    try:

        ieee_df = pd.read_csv(
            io.BytesIO(contents),
            sep=";",
            header=None,
            engine="python",
        )

        print(
            "\n[CSV CHECK] IEEE semicolon"
        )

        print(
            "IEEE shape:",
            ieee_df.shape
        )

        if (
            not ieee_df.empty
            and looks_like_ieee_semicolon(
                ieee_df
            )
        ):

            x_column = ieee_df.columns[-2]
            y_column = ieee_df.columns[-1]

            print(
                "FORMAT: IEEE PHM 2012 semicolon"
            )

            print(
                "X column:",
                x_column
            )

            print(
                "Y column:",
                y_column
            )

            features = (
                raw_single_csv_to_features(
                    ieee_df,
                    x_column,
                    y_column,
                )
            )

            return (
                features,
                len(ieee_df),
                "ieee_semicolon",
                ieee_df,
            )

    except Exception as e:

        print(
            "IEEE semicolon parsing failed:",
            repr(e)
        )


    # ========================================================
    # STEP 3
    # HEADERLESS COMMA
    # ========================================================

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=None,
            engine="python",
        )

        print(
            "\n[CSV CHECK] headerless comma"
        )

        print(
            "Raw shape:",
            raw_df.shape
        )

        if raw_df.empty:

            raise ValueError(
                "CSV is empty."
            )

        numeric_df = raw_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        numeric_columns = []

        for column in numeric_df.columns:

            valid_count = int(
                numeric_df[column]
                .notna()
                .sum()
            )

            if valid_count >= max(
                10,
                int(len(raw_df) * 0.90)
            ):

                numeric_columns.append(
                    column
                )

        if len(numeric_columns) < 2:

            raise ValueError(
                "Could not identify two numeric "
                "sensor columns."
            )

        x_column = numeric_columns[-2]
        y_column = numeric_columns[-1]

        print(
            "FORMAT: headerless comma X/Y"
        )

        print(
            "X column index:",
            x_column
        )

        print(
            "Y column index:",
            y_column
        )

        clean_df = pd.DataFrame({
            "x": numeric_df[x_column],
            "y": numeric_df[y_column],
        })

        features = raw_single_csv_to_features(
            clean_df,
            "x",
            "y",
        )

        return (
            features,
            len(raw_df),
            "headerless_xy",
            raw_df,
        )

    except Exception as e:

        print(
            "Headerless comma parsing failed:",
            repr(e)
        )


    # ========================================================
    # FINAL ERROR
    # ========================================================

    raise ValueError(
        "Could not identify the uploaded CSV format.\n\n"
        "Supported formats:\n"
        "1. IEEE PHM 2012 semicolon raw CSV\n"
        "2. Headerless comma X/Y CSV\n"
        "3. Header-based X/Y CSV\n"
        "4. Multi-measurement X/Y CSV\n"
        "5. Engineered 20-feature CSV"
    )


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(feature_df):

    if FEATURE_MEAN is None:
        raise RuntimeError(
            "FEATURE_MEAN is not loaded."
        )

    if FEATURE_STD is None:
        raise RuntimeError(
            "FEATURE_STD is not loaded."
        )

    data = feature_df[
        FEATURE_COLUMNS
    ].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Fill missing values using the feature-row median.
    for column in FEATURE_COLUMNS:

        if data[column].isna().all():

            # Use training mean for a completely missing
            # feature rather than zero in raw feature space.
            data[column] = float(
                FEATURE_MEAN[
                    FEATURE_COLUMNS.index(column)
                ]
            )

        else:

            data[column] = (
                data[column]
                .fillna(
                    data[column].median()
                )
            )

    values = data.to_numpy(
        dtype=np.float32
    )

    normalized = (
        values - FEATURE_MEAN
    ) / FEATURE_STD

    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    normalized = normalized.astype(
        np.float32
    )

    print(
        "\nNORMALIZED FEATURE STATISTICS"
    )

    print(
        "min :",
        float(normalized.min())
    )

    print(
        "max :",
        float(normalized.max())
    )

    print(
        "mean:",
        float(normalized.mean())
    )

    print(
        "std :",
        float(normalized.std())
    )

    return normalized


# ============================================================
# SEQUENCES
# ============================================================

def create_sequences(normalized_features):

    n = len(normalized_features)

    if n < WINDOW_SIZE:

        raise ValueError(
            f"Only {n} feature rows were created. "
            f"The model requires at least "
            f"{WINDOW_SIZE} consecutive rows."
        )

    number_of_sequences = (
        n - WINDOW_SIZE + 1
    )

    X = np.empty(
        (
            number_of_sequences,
            WINDOW_SIZE,
            NUM_FEATURES,
        ),
        dtype=np.float32,
    )

    for i in range(number_of_sequences):

        X[i] = normalized_features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# INVERSE LOG RUL
# ============================================================

def inverse_log_rul(raw_predictions):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64
    )

    # V4 training transformation:
    #
    # y_scaled = log1p(RUL) / log1p(2773)
    #
    # Therefore:
    #
    # RUL = expm1(y_scaled * log1p(2773))

    predictions = np.expm1(
        raw_predictions * LOG_RUL_MAX
    )

    predictions = np.clip(
        predictions,
        0.0,
        TRAIN_RUL_MAX
    )

    return predictions


# ============================================================
# RISK
# ============================================================

def calculate_risk(rul):

    if rul <= 20:
        return "HIGH"

    if rul <= 50:
        return "MEDIUM"

    if rul <= 100:
        return "LOW"

    return "NORMAL"


# ============================================================
# MAINTENANCE
# ============================================================

def maintenance_recommendation(rul):

    if rul <= 20:

        return (
            "Immediate maintenance recommended. "
            "Inspect the bearing and critical components "
            "before continued operation."
        )

    if rul <= 50:

        return (
            "Maintenance should be scheduled soon. "
            "Inspect vibration levels and bearing condition."
        )

    if rul <= 100:

        return (
            "Continue monitoring the equipment. "
            "Schedule preventive inspection based on trend."
        )

    return (
        "Equipment condition appears healthy. "
        "Continue routine condition monitoring."
    )


# ============================================================
# SENSOR DATA FOR FRONTEND
# ============================================================

def build_sensor_chart(feature_df):

    rows = []

    for i, row in feature_df.iterrows():

        rows.append({
            "time": int(i + 1),

            "temperature": round(
                float(row["x_rms"]),
                4
            ),

            "vibration": round(
                float(row["y_rms"]),
                4
            ),

            "pressure": round(
                float(row["x_peak_to_peak"]),
                4
            ),
        })

    return rows


# ============================================================
# MC DROPOUT
# ============================================================

def mc_dropout_predictions(
    X,
    samples=20,
):

    if model is None:
        raise RuntimeError(
            "Model is not loaded."
        )

    predictions = []

    for _ in range(samples):

        try:

            output = model(
                X,
                training=True
            )

            output = (
                output
                .numpy()
                .reshape(-1)
            )

        except Exception:

            output = (
                model.predict(
                    X,
                    verbose=0
                )
                .reshape(-1)
            )

        predictions.append(output)

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    return predictions


# ============================================================
# UNCERTAINTY
# ============================================================

def calculate_uncertainty_data(X):

    mc_raw = mc_dropout_predictions(
        X,
        samples=20
    )

    mc_rul = inverse_log_rul(
        mc_raw
    )

    latest_values = mc_rul[:, -1]

    mean_rul = float(
        np.mean(latest_values)
    )

    std_rul = float(
        np.std(latest_values)
    )

    confidence = (
        100.0
        *
        (
            1.0
            /
            (
                1.0
                +
                std_rul
                /
                max(mean_rul, 1.0)
            )
        )
    )

    confidence = float(
        np.clip(
            confidence,
            0.0,
            99.9
        )
    )

    if std_rul < 5:
        level = "LOW"

    elif std_rul < 15:
        level = "MEDIUM"

    else:
        level = "HIGH"

    return {
        "available": True,
        "confidence_percentage": round(
            confidence,
            2
        ),
        "prediction_std": round(
            std_rul,
            2
        ),
        "uncertainty_level": level,
        "mc_samples": 20,
    }


@app.get("/uncertainty")
def uncertainty():

    global LAST_X

    if LAST_X is None:

        return {
            "available": False,
            "confidence_percentage": None,
            "prediction_std": None,
            "uncertainty_level": "Not Available",
        }

    try:

        return calculate_uncertainty_data(
            LAST_X
        )

    except Exception as e:

        print(
            "UNCERTAINTY ERROR:",
            repr(e)
        )

        return {
            "available": False,
            "confidence_percentage": None,
            "prediction_std": None,
            "uncertainty_level": "Unavailable",
            "error": str(e),
        }


# ============================================================
# MAINTENANCE ENDPOINT
# ============================================================

@app.get("/maintenance")
def maintenance():

    global LAST_RESULT

    if LAST_RESULT is None:

        return {
            "available": False,
            "Risk_Level": "Not Available",
            "Recommendations": (
                "Upload equipment sensor data first."
            ),
        }

    return {
        "available": True,
        "Risk_Level": LAST_RESULT["risk"],
        "Recommendations": LAST_RESULT[
            "maintenance_recommendation"
        ],
        "Predicted_RUL": LAST_RESULT[
            "predicted_rul"
        ],
    }


# ============================================================
# SHAP
# ============================================================

@app.get("/shap")
def shap_explanation():

    global LAST_X

    if LAST_X is None:
        return []

    try:

        X = LAST_X[-1:]

        background_size = min(
            5,
            len(LAST_X)
        )

        background = LAST_X[
            -background_size:
        ]

        print(
            "\nRunning SHAP explanation..."
        )

        explainer = shap.GradientExplainer(
            model,
            background
        )

        shap_values = explainer.shap_values(
            X
        )

        if isinstance(
            shap_values,
            list
        ):

            shap_values = shap_values[0]

        shap_values = np.asarray(
            shap_values
        )

        # Common Keras output:
        # samples × timesteps × features

        if shap_values.ndim == 4:

            shap_values = np.squeeze(
                shap_values,
                axis=-1
            )

        if shap_values.ndim != 3:

            raise ValueError(
                "Unexpected SHAP shape: "
                f"{shap_values.shape}"
            )

        feature_importance = np.mean(
            np.abs(shap_values),
            axis=(0, 1)
        )

        results = []

        for feature, importance in zip(
            FEATURE_COLUMNS,
            feature_importance
        ):

            results.append({
                "feature": feature,
                "mean_abs_shap": round(
                    float(importance),
                    6
                ),
            })

        results.sort(
            key=lambda x: x["mean_abs_shap"],
            reverse=True
        )

        print(
            "SHAP calculated successfully."
        )

        return results

    except Exception as e:

        print(
            "\nSHAP ERROR:",
            repr(e)
        )

        # ----------------------------------------------------
        # GRADIENT FALLBACK
        # ----------------------------------------------------

        try:

            X_tensor = tf.convert_to_tensor(
                LAST_X[-1:],
                dtype=tf.float32
            )

            with tf.GradientTape() as tape:

                tape.watch(X_tensor)

                output = model(
                    X_tensor,
                    training=False
                )

                output = tf.reduce_sum(
                    output
                )

            gradients = tape.gradient(
                output,
                X_tensor
            )

            if gradients is None:

                raise ValueError(
                    "Gradient calculation returned None."
                )

            importance = (
                tf.reduce_mean(
                    tf.abs(gradients),
                    axis=(0, 1)
                )
                .numpy()
            )

            results = []

            for feature, value in zip(
                FEATURE_COLUMNS,
                importance
            ):

                results.append({
                    "feature": feature,
                    "mean_abs_shap": round(
                        float(value),
                        6
                    ),
                })

            results.sort(
                key=lambda x: x["mean_abs_shap"],
                reverse=True
            )

            return results

        except Exception as fallback_error:

            print(
                "SHAP FALLBACK ERROR:",
                repr(fallback_error)
            )

            return []


# ============================================================
# INPUT FINGERPRINT
# ============================================================

def calculate_file_hash(contents):

    return hashlib.sha256(
        contents
    ).hexdigest()


def calculate_feature_fingerprint(feature_df):

    numeric_values = (
        feature_df[
            FEATURE_COLUMNS
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    return hashlib.sha256(
        numeric_values.tobytes()
    ).hexdigest()[:16]


# ============================================================
# PREDICT
# ============================================================

@app.post("/predict")
async def predict_rul(
    file: UploadFile = File(...)
):

    global LAST_RESULT
    global LAST_X
    global LAST_FEATURE_DF
    global LAST_RAW_DF

    # --------------------------------------------------------
    # BASIC VALIDATION
    # --------------------------------------------------------

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Model is not loaded."
        )

    if (
        FEATURE_MEAN is None
        or FEATURE_STD is None
    ):

        raise HTTPException(
            status_code=500,
            detail=(
                "Training feature statistics "
                "are not loaded."
            )
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    if not file.filename.lower().endswith(".csv"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:

        # ====================================================
        # READ FILE
        # ====================================================

        contents = await file.read()

        if not contents:

            raise ValueError(
                "Uploaded file is empty."
            )

        file_hash = calculate_file_hash(
            contents
        )

        print()
        print("=" * 80)
        print("DYNAMIC RUL PREDICTION")
        print("=" * 80)

        print(
            "Filename:",
            file.filename
        )

        print(
            "Uploaded bytes:",
            len(contents)
        )

        print(
            "File SHA256:",
            file_hash[:16]
        )

        # ====================================================
        # CSV → FEATURES
        # ====================================================

        (
            feature_df,
            input_rows,
            detected_format,
            raw_dataframe,
        ) = read_uploaded_csv(
            contents
        )

        LAST_RAW_DF = raw_dataframe.copy()

        LAST_FEATURE_DF = (
            feature_df.copy()
        )

        print()
        print(
            "Detected format:",
            detected_format
        )

        print(
            "Input rows:",
            input_rows
        )

        print(
            "Generated feature rows:",
            len(feature_df)
        )

        print(
            "Feature shape:",
            feature_df.shape
        )

        # ====================================================
        # FEATURE FINGERPRINT
        # ====================================================

        feature_hash = (
            calculate_feature_fingerprint(
                feature_df
            )
        )

        print(
            "Feature fingerprint:",
            feature_hash
        )

        # ====================================================
        # SHOW FEATURE VALUES
        # ====================================================

        print(
            "\nFIRST FEATURE ROW:"
        )

        print(
            feature_df.iloc[0].to_dict()
        )

        print(
            "\nLAST FEATURE ROW:"
        )

        print(
            feature_df.iloc[-1].to_dict()
        )

        # ====================================================
        # VALIDATE FEATURE COUNT
        # ====================================================

        if len(feature_df) < WINDOW_SIZE:

            raise ValueError(
                f"Only {len(feature_df)} feature rows "
                f"were generated. At least "
                f"{WINDOW_SIZE} are required."
            )

        # ====================================================
        # NORMALIZATION
        # ====================================================

        normalized = normalize_features(
            feature_df
        )

        # ====================================================
        # SEQUENCES
        # ====================================================

        X = create_sequences(
            normalized
        )

        LAST_X = X.copy()

        print(
            "\nMODEL INPUT:"
        )

        print(
            "Shape:",
            X.shape
        )

        print(
            "min :",
            float(X.min())
        )

        print(
            "max :",
            float(X.max())
        )

        print(
            "mean:",
            float(X.mean())
        )

        print(
            "std :",
            float(X.std())
        )

        # ====================================================
        # IMPORTANT INPUT DIFFERENCE CHECK
        # ====================================================

        latest_sequence = X[-1]

        print(
            "\nLATEST SEQUENCE FINGERPRINT:"
        )

        print(
            hashlib.sha256(
                latest_sequence.tobytes()
            ).hexdigest()[:16]
        )

        # ====================================================
        # MODEL PREDICTION
        # ====================================================

        raw_output = model.predict(
            X,
            batch_size=64,
            verbose=0
        )

        raw_predictions = np.asarray(
            raw_output,
            dtype=np.float64
        ).reshape(-1)

        if len(raw_predictions) == 0:

            raise ValueError(
                "Model returned no predictions."
            )

        if not np.isfinite(
            raw_predictions
        ).all():

            raise ValueError(
                "Model returned NaN or Inf predictions."
            )

        print(
            "\nRAW MODEL OUTPUT:"
        )

        print(
            "shape:",
            raw_predictions.shape
        )

        print(
            "min :",
            float(raw_predictions.min())
        )

        print(
            "max :",
            float(raw_predictions.max())
        )

        print(
            "mean:",
            float(raw_predictions.mean())
        )

        print(
            "last:",
            float(raw_predictions[-1])
        )

        # ====================================================
        # REAL RUL
        # ====================================================

        predictions = inverse_log_rul(
            raw_predictions
        )

        print(
            "\nREAL RUL:"
        )

        print(
            "min :",
            float(predictions.min())
        )

        print(
            "max :",
            float(predictions.max())
        )

        print(
            "mean:",
            float(predictions.mean())
        )

        print(
            "first:",
            float(predictions[0])
        )

        print(
            "last:",
            float(predictions[-1])
        )

        # ====================================================
        # CURRENT CONDITION
        # ====================================================

        final_rul = float(
            predictions[-1]
        )

        average_rul = float(
            predictions.mean()
        )

        minimum_rul = float(
            predictions.min()
        )

        maximum_rul = float(
            predictions.max()
        )

        # ====================================================
        # TREND
        # ====================================================

        if len(predictions) > 1:

            trend = float(
                predictions[-1]
                -
                predictions[0]
            )

        else:

            trend = 0.0

        # ====================================================
        # RISK
        # ====================================================

        risk = calculate_risk(
            final_rul
        )

        # ====================================================
        # RECOMMENDATION
        # ====================================================

        recommendation = (
            maintenance_recommendation(
                final_rul
            )
        )

        # ====================================================
        # SENSOR CHART
        # ====================================================

        sensor_data = build_sensor_chart(
            feature_df
        )

        # ====================================================
        # INITIAL RESULT
        # ====================================================

        result = {

            "success": True,

            "filename":
                file.filename,

            "file_hash":
                file_hash[:16],

            "feature_fingerprint":
                feature_hash,

            "input_format":
                detected_format,

            "model":
                "Hybrid Transformer-BiLSTM V4",

            "dataset":
                "IEEE PHM 2012",

            "input_rows":
                int(input_rows),

            "feature_rows":
                int(len(feature_df)),

            "sequence_count":
                int(len(X)),

            "predicted_rul":
                round(
                    final_rul,
                    2
                ),

            "average_rul":
                round(
                    average_rul,
                    2
                ),

            "minimum_rul":
                round(
                    minimum_rul,
                    2
                ),

            "maximum_rul":
                round(
                    maximum_rul,
                    2
                ),

            "prediction_trend":
                round(
                    trend,
                    2
                ),

            "risk":
                risk,

            "maintenance_recommendation":
                recommendation,

            "predictions": [
                round(
                    float(v),
                    2
                )
                for v in predictions
            ],

            "sensor_data":
                sensor_data,

            "confidence":
                None,

            "uncertainty":
                None,

            "uncertainty_level":
                None,

            "shap_available":
                True,
        }

        # ====================================================
        # SAVE RESULT BEFORE UNCERTAINTY
        # ====================================================

        LAST_RESULT = result

        # ====================================================
        # UNCERTAINTY
        # ====================================================

        try:

            uncertainty_data = (
                calculate_uncertainty_data(
                    X
                )
            )

            result["confidence"] = (
                uncertainty_data.get(
                    "confidence_percentage"
                )
            )

            result["uncertainty"] = (
                uncertainty_data.get(
                    "prediction_std"
                )
            )

            result["uncertainty_level"] = (
                uncertainty_data.get(
                    "uncertainty_level"
                )
            )

        except Exception as e:

            print(
                "Confidence calculation failed:",
                repr(e)
            )

        # ====================================================
        # FINAL RESULT SAVE
        # ====================================================

        LAST_RESULT = result

        # ====================================================
        # CONSOLE OUTPUT
        # ====================================================

        print()
        print("=" * 80)
        print("FINAL RESULT")
        print("=" * 80)

        print(
            "File:",
            file.filename
        )

        print(
            "Format:",
            detected_format
        )

        print(
            "Feature fingerprint:",
            feature_hash
        )

        print(
            "Final RUL:",
            round(final_rul, 2)
        )

        print(
            "Average RUL:",
            round(average_rul, 2)
        )

        print(
            "Minimum RUL:",
            round(minimum_rul, 2)
        )

        print(
            "Maximum RUL:",
            round(maximum_rul, 2)
        )

        print(
            "Trend:",
            round(trend, 2)
        )

        print(
            "Risk:",
            risk
        )

        print(
            "Confidence:",
            result["confidence"]
        )

        print(
            "Uncertainty:",
            result["uncertainty"]
        )

        print(
            "Recommendation:",
            recommendation
        )

        print("=" * 80)

        return result

    except ValueError as e:

        print()
        print(
            "PREDICTION VALUE ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        print()
        print(
            "PREDICTION ERROR:",
            repr(e)
        )

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Prediction failed: {str(e)}"
            )
        )