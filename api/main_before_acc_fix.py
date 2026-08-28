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
# MODEL
# ============================================================

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
    / "hybrid_transformer_bilstm_ieee_improved_v4.keras"
)


# ============================================================
# TRAINING FEATURE STATISTICS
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
# TRAINING RUL TRANSFORMATION
# ============================================================

TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="8.0.0",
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
    print("=" * 90)
    print("STARTING PREDICTIVE MAINTENANCE API V8")
    print("=" * 90)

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
    # VALIDATE MODEL INPUT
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

    print("\nFEATURE STATISTICS LOADED")

    print("Mean shape    :", FEATURE_MEAN.shape)
    print("Std shape     :", FEATURE_STD.shape)
    print("TRAIN_RUL_MAX :", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX   :", LOG_RUL_MAX)

    print()
    print("=" * 90)
    print("API READY")
    print("=" * 90)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "running",
        "version": "8.0.0",
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "features": NUM_FEATURES,
        "dynamic_prediction": True,
        "shap_available": True,
        "uncertainty_available": True,
        "normalization": "training feature_mean.npy + feature_std.npy",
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
        "api_version": "8.0.0",
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "training_rul_max": TRAIN_RUL_MAX,
        "log_rul_max": LOG_RUL_MAX,
        "feature_mean": str(FEATURE_MEAN_PATH),
        "feature_std": str(FEATURE_STD_PATH),
        "dynamic_csv_prediction": True,
        "supported_formats": [
            "engineered 20-feature CSV",
            "header-based X/Y CSV",
            "headerless comma X/Y CSV",
            "IEEE PHM semicolon raw CSV",
            "multi-measurement X/Y CSV",
        ],
    }


# ============================================================
# COLUMN NORMALIZATION
# ============================================================

def normalized_column_map(df):

    return {
        str(column).strip().lower(): column
        for column in df.columns
    }


# ============================================================
# FEATURE CALCULATION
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
        np.sqrt(
            np.mean(values ** 2)
        )
    )

    minimum = float(np.min(values))

    maximum = float(np.max(values))

    peak_to_peak = float(
        maximum - minimum
    )

    abs_mean = float(
        np.mean(
            np.abs(values)
        )
    )

    if rms <= 1e-12:

        crest_factor = 0.0

    else:

        crest_factor = float(
            np.max(
                np.abs(values)
            ) / rms
        )

    if std <= 1e-12:

        skewness = 0.0
        kurtosis = 0.0

    else:

        centered = values - mean

        skewness = float(
            np.mean(
                centered ** 3
            ) / (std ** 3)
        )

        # IMPORTANT:
        # Training pipeline uses raw fourth standardized moment.
        kurtosis = float(
            np.mean(
                centered ** 4
            ) / (std ** 4)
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
# ENGINEERED CSV DETECTION
# ============================================================

def is_engineered_feature_csv(df):

    columns = set(
        normalized_column_map(df).keys()
    )

    return all(
        feature in columns
        for feature in FEATURE_COLUMNS
    )


# ============================================================
# ENGINEERED CSV
# ============================================================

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

    output = output.dropna(
        how="all"
    )

    if output.empty:
        raise ValueError(
            "No valid engineered feature rows."
        )

    for column in FEATURE_COLUMNS:

        if output[column].isna().all():

            output[column] = float(
                FEATURE_MEAN[
                    FEATURE_COLUMNS.index(column)
                ]
            )

        else:

            output[column] = (
                output[column]
                .fillna(
                    output[column].median()
                )
            )

    return output.reset_index(
        drop=True
    )


# ============================================================
# FIND X/Y COLUMNS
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

        return x_column, y_column

    raise ValueError(
        "Could not identify named X/Y vibration columns."
    )


# ============================================================
# NUMERIC COLUMN FALLBACK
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

        required_count = max(
            10,
            int(len(df) * 0.80)
        )

        if valid_count >= required_count:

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
# DETECT MEASUREMENT COLUMN
# ============================================================

def detect_measurement_column(df):

    column_map = normalized_column_map(df)

    possible_names = [
        "measurement",
        "measurement_id",
        "measurementid",
        "file_id",
        "fileid",
        "sample",
        "sample_id",
        "cycle",
        "cycle_id",
    ]

    for name in possible_names:

        if name in column_map:

            return column_map[name]

    return None


# ============================================================
# RAW SINGLE CSV → TEMPORAL FEATURE ROWS
# ============================================================

def raw_single_csv_to_features(
    df,
    x_column=None,
    y_column=None,
):
    """
    Convert a raw X/Y signal into chronological
    20-feature rows.

    IMPORTANT:

    Raw samples
        ↓
    chronological chunks
        ↓
    20 statistical features per chunk
        ↓
    30-row sliding model windows
        ↓
    model prediction
    """

    # --------------------------------------------------------
    # FIND X/Y
    # --------------------------------------------------------

    if x_column is None or y_column is None:

        try:

            x_column, y_column = find_xy_columns(df)

        except ValueError:

            x_column, y_column = (
                find_last_two_numeric_columns(df)
            )

    print("X column:", x_column)
    print("Y column:", y_column)

    # --------------------------------------------------------
    # CONVERT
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
    # KEEP PAIRED VALID SAMPLES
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
    # MINIMUM RAW DATA
    # --------------------------------------------------------

    minimum_samples = WINDOW_SIZE * 10

    if len(x) < minimum_samples:

        raise ValueError(
            f"Raw CSV contains only {len(x)} valid paired "
            f"X/Y samples. At least {minimum_samples} "
            f"samples are required."
        )

    # --------------------------------------------------------
    # DETERMINE CHUNK SIZE
    # --------------------------------------------------------
    #
    # Generate around 60 chronological feature rows.
    #
    # If the file has 6000 raw samples:
    #
    #     ~100 samples/chunk
    #     ~60 feature rows
    #
    # Then:
    #
    #     60 - 30 + 1 = 31 model sequences
    #
    # --------------------------------------------------------

    target_rows = min(
        60,
        max(
            WINDOW_SIZE,
            len(x) // 10
        )
    )

    chunk_size = max(
        10,
        int(
            np.ceil(
                len(x) / target_rows
            )
        )
    )

    print(
        "Target feature rows:",
        target_rows
    )

    print(
        "Samples per feature chunk:",
        chunk_size
    )

    # --------------------------------------------------------
    # CREATE CHRONOLOGICAL FEATURES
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

        if len(x_chunk) >= 10:

            x_features = calculate_features(
                x_chunk
            )

            y_features = calculate_features(
                y_chunk
            )

            rows.append(
                x_features + y_features
            )

        start = end

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    if len(rows) < WINDOW_SIZE:

        raise ValueError(
            f"Only {len(rows)} feature rows were created. "
            f"At least {WINDOW_SIZE} are required."
        )

    # --------------------------------------------------------
    # DATAFRAME
    # --------------------------------------------------------

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    result = result.replace(
        [np.inf, -np.inf],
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
        "Generated feature shape:",
        result.shape
    )

    return result


# ============================================================
# RAW MULTI-MEASUREMENT CSV
# ============================================================

def raw_multi_measurement_csv_to_features(df):

    measurement_column = (
        detect_measurement_column(df)
    )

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
        "Measurement groups:",
        len(grouped)
    )

    for measurement_id, group in grouped:

        try:

            row = raw_measurement_to_feature_row(
                group,
                x_column,
                y_column
            )

            rows.append(row)

        except Exception as e:

            print(
                f"Skipping measurement {measurement_id}:",
                repr(e)
            )

    if not rows:

        return None

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    return result.reset_index(
        drop=True
    )


# ============================================================
# SINGLE MEASUREMENT FEATURE ROW
# ============================================================

def raw_measurement_to_feature_row(
    df,
    x_column,
    y_column,
):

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

    if len(x) < 10:

        raise ValueError(
            "Not enough paired X/Y samples."
        )

    return (
        calculate_features(x)
        +
        calculate_features(y)
    )


# ============================================================
# IEEE SEMICOLON DETECTION
# ============================================================

def looks_like_ieee_semicolon(df):

    if df.shape[1] < 3:

        return False

    numeric_test = df.iloc[:, -2:].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if len(numeric_test) == 0:

        return False

    valid_fraction = (
        numeric_test
        .notna()
        .all(axis=1)
        .mean()
    )

    return valid_fraction >= 0.90


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(contents):

    if not contents:

        raise ValueError(
            "Uploaded CSV is empty."
        )

    # ========================================================
    # 1. COMMA + HEADER
    # ========================================================

    try:

        df_header = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=0,
            engine="python",
        )

        print()
        print("[CSV CHECK] comma/header")
        print("Shape:", df_header.shape)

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
            # X/Y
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

                # --------------------------------------------
                # MULTI MEASUREMENT
                # --------------------------------------------

                if measurement_column is not None:

                    print(
                        "FORMAT: multi-measurement X/Y"
                    )

                    features = (
                        raw_multi_measurement_csv_to_features(
                            df_header
                        )
                    )

                    if (
                        features is not None
                        and
                        len(features) >= WINDOW_SIZE
                    ):

                        return (
                            features,
                            len(df_header),
                            "multi_measurement",
                            df_header,
                        )

                # --------------------------------------------
                # SINGLE RAW X/Y
                # --------------------------------------------

                print(
                    "FORMAT: header-based X/Y"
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
                    "Named X/Y columns not found."
                )

    except Exception as e:

        print(
            "Comma/header parser failed:",
            repr(e)
        )

    # ========================================================
    # 2. IEEE PHM SEMICOLON
    # ========================================================

    try:

        ieee_df = pd.read_csv(
            io.BytesIO(contents),
            sep=";",
            header=None,
            engine="python",
        )

        print()
        print("[CSV CHECK] IEEE semicolon")
        print(
            "Shape:",
            ieee_df.shape
        )

        if (
            not ieee_df.empty
            and
            looks_like_ieee_semicolon(
                ieee_df
            )
        ):

            x_column = ieee_df.columns[-2]
            y_column = ieee_df.columns[-1]

            print(
                "FORMAT: IEEE PHM 2012 semicolon"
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
            "IEEE parser failed:",
            repr(e)
        )

    # ========================================================
    # 3. HEADERLESS COMMA
    # ========================================================

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=None,
            engine="python",
        )

        print()
        print("[CSV CHECK] headerless comma")
        print(
            "Shape:",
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

            required_count = max(
                10,
                int(
                    len(raw_df) * 0.90
                )
            )

            if valid_count >= required_count:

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
            "X column:",
            x_column
        )

        print(
            "Y column:",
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
            "Headerless parser failed:",
            repr(e)
        )

    # ========================================================
    # FINAL ERROR
    # ========================================================

    raise ValueError(
        "Could not identify the uploaded CSV format.\n\n"
        "Supported formats:\n"
        "1. Engineered 20-feature CSV\n"
        "2. Header-based X/Y CSV\n"
        "3. Headerless comma X/Y CSV\n"
        "4. IEEE PHM 2012 semicolon CSV\n"
        "5. Multi-measurement X/Y CSV"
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

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    for index, column in enumerate(
        FEATURE_COLUMNS
    ):

        if data[column].isna().all():

            data[column] = float(
                FEATURE_MEAN[index]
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

    # --------------------------------------------------------
    # TRAINING NORMALIZATION
    # --------------------------------------------------------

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

    print()
    print("NORMALIZED FEATURES")
    print(
        "min  :",
        float(normalized.min())
    )
    print(
        "max  :",
        float(normalized.max())
    )
    print(
        "mean :",
        float(normalized.mean())
    )
    print(
        "std  :",
        float(normalized.std())
    )

    return normalized


# ============================================================
# SEQUENCE CREATION
# ============================================================

def create_sequences(normalized_features):

    n = len(normalized_features)

    if n < WINDOW_SIZE:

        raise ValueError(
            f"Only {n} feature rows available. "
            f"Model requires {WINDOW_SIZE}."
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

    for i in range(
        number_of_sequences
    ):

        X[i] = normalized_features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# RUL INVERSE TRANSFORMATION
# ============================================================

def inverse_log_rul(raw_predictions):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64
    )

    predictions = np.expm1(
        raw_predictions
        *
        LOG_RUL_MAX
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
# SENSOR CHART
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

        predictions.append(
            output
        )

    return np.asarray(
        predictions,
        dtype=np.float64
    )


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


# ============================================================
# UNCERTAINTY ENDPOINT
# ============================================================

@app.get("/uncertainty")
def uncertainty():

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

        print()
        print(
            "Running SHAP explanation..."
        )

        explainer = shap.GradientExplainer(
            model,
            background
        )

        shap_values = (
            explainer.shap_values(X)
        )

        if isinstance(
            shap_values,
            list
        ):

            shap_values = shap_values[0]

        shap_values = np.asarray(
            shap_values
        )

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
            key=lambda item:
                item["mean_abs_shap"],
            reverse=True
        )

        print(
            "SHAP calculated successfully."
        )

        return results

    except Exception as e:

        print()
        print(
            "SHAP ERROR:",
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
                key=lambda item:
                    item["mean_abs_shap"],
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
# FILE HASH
# ============================================================

def calculate_file_hash(contents):

    return hashlib.sha256(
        contents
    ).hexdigest()


# ============================================================
# FEATURE HASH
# ============================================================

def calculate_feature_fingerprint(
    feature_df
):

    values = (
        feature_df[
            FEATURE_COLUMNS
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    return hashlib.sha256(
        values.tobytes()
    ).hexdigest()[:16]


# ============================================================
# ARRAY FINGERPRINT
# ============================================================

def calculate_array_fingerprint(array):

    return hashlib.sha256(
        np.asarray(array)
        .astype(np.float32)
        .tobytes()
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
    # VALIDATION
    # --------------------------------------------------------

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Model is not loaded."
        )

    if (
        FEATURE_MEAN is None
        or
        FEATURE_STD is None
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
                "Uploaded CSV is empty."
            )

        file_hash = calculate_file_hash(
            contents
        )

        print()
        print("=" * 90)
        print("DYNAMIC RUL PREDICTION")
        print("=" * 90)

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
            "Feature rows:",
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
        # FEATURE DIFFERENCE DEBUG
        # ====================================================

        print()
        print(
            "FEATURE SUMMARY:"
        )

        print(
            feature_df[
                FEATURE_COLUMNS
            ]
            .describe()
            .round(4)
            .to_string()
        )

        # ====================================================
        # REQUIRE 30 ROWS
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
        # CREATE SEQUENCES
        # ====================================================

        X = create_sequences(
            normalized
        )

        LAST_X = X.copy()

        print()
        print(
            "MODEL INPUT"
        )

        print(
            "Shape:",
            X.shape
        )

        print(
            "min:",
            float(X.min())
        )

        print(
            "max:",
            float(X.max())
        )

        print(
            "mean:",
            float(X.mean())
        )

        print(
            "std:",
            float(X.std())
        )

        # ====================================================
        # MODEL INPUT FINGERPRINT
        # ====================================================

        sequence_hash = (
            calculate_array_fingerprint(
                X[-1]
            )
        )

        print(
            "Latest sequence fingerprint:",
            sequence_hash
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
                "Model returned NaN or Inf."
            )

        # ====================================================
        # RAW OUTPUT
        # ====================================================

        print()
        print(
            "RAW MODEL OUTPUT"
        )

        print(
            "shape:",
            raw_predictions.shape
        )

        print(
            "min:",
            float(raw_predictions.min())
        )

        print(
            "max:",
            float(raw_predictions.max())
        )

        print(
            "mean:",
            float(raw_predictions.mean())
        )

        print(
            "first:",
            float(raw_predictions[0])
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

        print()
        print(
            "REAL RUL PREDICTIONS"
        )

        print(
            "min:",
            float(predictions.min())
        )

        print(
            "max:",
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
        # FINAL VALUES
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
        # MAINTENANCE
        # ====================================================

        recommendation = (
            maintenance_recommendation(
                final_rul
            )
        )

        # ====================================================
        # SENSOR DATA
        # ====================================================

        sensor_data = build_sensor_chart(
            feature_df
        )

        # ====================================================
        # RESULT
        # ====================================================

        result = {

            "success": True,

            "filename":
                file.filename,

            "file_hash":
                file_hash[:16],

            "feature_fingerprint":
                feature_hash,

            "sequence_fingerprint":
                sequence_hash,

            "input_format":
                detected_format,

            "model":
                "Hybrid Transformer-BiLSTM V4",

            "dataset":
                "IEEE PHM 2012",

            "window_size":
                WINDOW_SIZE,

            "num_features":
                NUM_FEATURES,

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
                    float(value),
                    2
                )
                for value in predictions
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
        # SAVE RESULT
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
                uncertainty_data[
                    "confidence_percentage"
                ]
            )

            result["uncertainty"] = (
                uncertainty_data[
                    "prediction_std"
                ]
            )

            result["uncertainty_level"] = (
                uncertainty_data[
                    "uncertainty_level"
                ]
            )

        except Exception as e:

            print(
                "Confidence calculation failed:",
                repr(e)
            )

        # ====================================================
        # FINAL SAVE
        # ====================================================

        LAST_RESULT = result

        # ====================================================
        # CONSOLE RESULT
        # ====================================================

        print()
        print("=" * 90)
        print("FINAL RESULT")
        print("=" * 90)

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
            "Sequence fingerprint:",
            sequence_hash
        )

        print(
            "Final RUL:",
            round(
                final_rul,
                2
            )
        )

        print(
            "Average RUL:",
            round(
                average_rul,
                2
            )
        )

        print(
            "Minimum RUL:",
            round(
                minimum_rul,
                2
            )
        )

        print(
            "Maximum RUL:",
            round(
                maximum_rul,
                2
            )
        )

        print(
            "Trend:",
            round(
                trend,
                2
            )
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

        print("=" * 90)

        return result

    # ========================================================
    # VALUE ERROR
    # ========================================================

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

    # ========================================================
    # GENERAL ERROR
    # ========================================================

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