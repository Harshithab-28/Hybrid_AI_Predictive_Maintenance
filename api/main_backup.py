from pathlib import Path
import io
import sys
import hashlib
import traceback
import re
import zipfile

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
# CUSTOM MODEL CLASSES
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
# CONFIG
# ============================================================

WINDOW_SIZE = 30
NUM_FEATURES = 20

TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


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
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="10.0.0",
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
    print("STARTING PREDICTIVE MAINTENANCE API V10")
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
    print("Model input shape :", model.input_shape)
    print("Model output shape:", model.output_shape)

    # --------------------------------------------------------
    # MODEL SHAPE
    # --------------------------------------------------------

    model_window = int(model.input_shape[1])
    model_features = int(model.input_shape[2])

    if model_window != WINDOW_SIZE:
        raise ValueError(
            f"Model expects window {model_window}, "
            f"but API uses {WINDOW_SIZE}."
        )

    if model_features != NUM_FEATURES:
        raise ValueError(
            f"Model expects {model_features} features, "
            f"but API uses {NUM_FEATURES}."
        )

    # --------------------------------------------------------
    # MEAN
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
    # STD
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
    # VALIDATE
    # --------------------------------------------------------

    if FEATURE_MEAN.shape != (NUM_FEATURES,):
        raise ValueError(
            f"feature_mean shape {FEATURE_MEAN.shape} "
            f"expected ({NUM_FEATURES},)."
        )

    if FEATURE_STD.shape != (NUM_FEATURES,):
        raise ValueError(
            f"feature_std shape {FEATURE_STD.shape} "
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

    print("\nTRAINING STATISTICS LOADED")
    print("Mean shape:", FEATURE_MEAN.shape)
    print("Std shape :", FEATURE_STD.shape)
    print("TRAIN_RUL_MAX:", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX  :", LOG_RUL_MAX)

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
        "version": "10.0.0",
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",

        "window_size": WINDOW_SIZE,
        "features": NUM_FEATURES,

        "dynamic_prediction": True,

        "shap_available": True,
        "uncertainty_available": True,

        "normalization":
            "training feature_mean.npy + feature_std.npy",

        "rul_transformation":
            "expm1(raw_output * log1p(2773))",

        "important_note":
            "One raw acceleration measurement produces one "
            "20-feature timestep. The model requires 30 "
            "chronological timesteps."
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",

        "model_loaded":
            model is not None,

        "feature_statistics_loaded":
            (
                FEATURE_MEAN is not None
                and FEATURE_STD is not None
            ),

        "shap_available": True,

        "input_shape":
            (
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
        "api_version": "10.0.0",

        "model":
            "Hybrid Transformer-BiLSTM V4",

        "dataset":
            "IEEE PHM 2012",

        "window_size":
            WINDOW_SIZE,

        "num_features":
            NUM_FEATURES,

        "training_rul_max":
            TRAIN_RUL_MAX,

        "log_rul_max":
            LOG_RUL_MAX,

        "dynamic_csv_prediction":
            True,

        "supported_formats": [
            "engineered 20-feature CSV",
            "header X/Y CSV",
            "headerless X/Y CSV",
            "IEEE acc CSV",
            "multi-measurement CSV",
            "generic numeric CSV",
            "ZIP containing multiple acc CSV files",
        ],

        "sequence_rule":
            "30 chronological feature rows = 1 model input window"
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
        np.sqrt(np.mean(values ** 2))
    )

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    peak_to_peak = maximum - minimum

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
            /
            (std ** 3)
        )

        kurtosis = float(
            np.mean(centered ** 4)
            /
            (std ** 4)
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
# ENGINEERED CSV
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

    output = pd.DataFrame()

    for feature in FEATURE_COLUMNS:

        source = column_map[feature]

        output[feature] = pd.to_numeric(
            df[source],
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

    for index, column in enumerate(
        FEATURE_COLUMNS
    ):

        if output[column].isna().all():

            output[column] = float(
                FEATURE_MEAN[index]
            )

        else:

            output[column] = output[column].fillna(
                output[column].median()
            )

    return output.astype(
        np.float32
    ).reset_index(drop=True)


# ============================================================
# FIND X/Y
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
        "Named X/Y columns not found."
    )


# ============================================================
# NUMERIC COLUMNS
# ============================================================

def get_numeric_columns(
    df,
    minimum_fraction=0.70
):

    numeric_columns = []

    required_count = max(
        10,
        int(len(df) * minimum_fraction)
    )

    for column in df.columns:

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        valid_count = int(
            converted.notna().sum()
        )

        if valid_count >= required_count:
            numeric_columns.append(column)

    return numeric_columns


# ============================================================
# LAST TWO NUMERIC COLUMNS
# ============================================================

def find_last_two_numeric_columns(df):

    numeric_columns = get_numeric_columns(df)

    if len(numeric_columns) < 2:
        raise ValueError(
            "Could not identify two numeric columns."
        )

    varying = []

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if (
            len(values) >= 10
            and values.nunique() > 1
        ):
            varying.append(column)

    if len(varying) < 2:
        raise ValueError(
            "Could not identify two varying sensor columns."
        )

    return varying[-2], varying[-1]


# ============================================================
# SINGLE ACC FILE → ONE FEATURE ROW
# ============================================================

def acc_csv_to_one_feature_row(df):

    try:

        x_column, y_column = find_xy_columns(df)

    except ValueError:

        x_column, y_column = (
            find_last_two_numeric_columns(df)
        )

    print("ACC X column:", x_column)
    print("ACC Y column:", y_column)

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
        "Valid paired acceleration samples:",
        len(x)
    )

    if len(x) < 10:
        raise ValueError(
            "Acceleration CSV contains fewer than "
            "10 valid X/Y samples."
        )

    return (
        calculate_features(x)
        +
        calculate_features(y)
    )


# ============================================================
# MULTIPLE ACC FILES
# ============================================================

def sort_acc_files(file_items):

    def extract_number(name):

        match = re.search(
            r"acc[_-]?(\d+)",
            name.lower()
        )

        if match:
            return int(match.group(1))

        return 10**12

    return sorted(
        file_items,
        key=lambda item: (
            extract_number(item[0]),
            item[0].lower()
        )
    )


def multiple_acc_files_to_features(
    file_items
):

    sorted_files = sort_acc_files(
        file_items
    )

    rows = []

    print()
    print("=" * 80)
    print("MULTIPLE ACC FILE MODE")
    print("=" * 80)

    for filename, contents in sorted_files:

        try:

            delimiter = detect_delimiter(
                contents
            )

            df = pd.read_csv(
                io.BytesIO(contents),
                sep=delimiter,
                header=0,
                engine="python"
            )

            row = acc_csv_to_one_feature_row(
                df
            )

            rows.append(row)

            print(
                "Processed:",
                filename
            )

        except Exception as e:

            print(
                "Skipping:",
                filename,
                repr(e)
            )

    if len(rows) < WINDOW_SIZE:

        raise ValueError(
            f"Only {len(rows)} valid ACC files "
            f"were processed. "
            f"The model requires at least "
            f"{WINDOW_SIZE} chronological ACC measurements."
        )

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    result = result.fillna(0.0)

    return result.astype(
        np.float32
    ).reset_index(drop=True)


# ============================================================
# RAW MULTI-MEASUREMENT CSV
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


def raw_measurement_to_feature_row(
    df,
    x_column,
    y_column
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
            "Not enough paired samples."
        )

    return (
        calculate_features(x)
        +
        calculate_features(y)
    )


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

    grouped = df.groupby(
        measurement_column,
        sort=True
    )

    rows = []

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
                "Skipping measurement:",
                measurement_id,
                repr(e)
            )

    if not rows:
        return None

    result = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    return result.astype(
        np.float32
    ).reset_index(drop=True)


# ============================================================
# GENERIC SINGLE SENSOR
# ============================================================

def generic_sensor_to_features(df):

    numeric_columns = get_numeric_columns(
        df
    )

    if not numeric_columns:
        raise ValueError(
            "No numeric sensor column found."
        )

    candidates = []

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if len(values) < 10:
            continue

        if values.nunique() > 1:
            candidates.append(column)

    if not candidates:
        candidates = numeric_columns

    sensor_column = candidates[-1]

    print(
        "Generic sensor column:",
        sensor_column
    )

    values = pd.to_numeric(
        df[sensor_column],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) < 10:
        raise ValueError(
            "Not enough sensor samples."
        )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Generic data is NOT assumed to be a true IEEE ACC
    # timestep sequence.
    #
    # We can only create a sequence from the signal itself
    # as a fallback.
    # --------------------------------------------------------

    target_rows = max(
        WINDOW_SIZE,
        min(60, len(values) // 10)
    )

    chunk_size = max(
        10,
        int(np.ceil(len(values) / target_rows))
    )

    rows = []

    start = 0

    while start < len(values):

        end = min(
            start + chunk_size,
            len(values)
        )

        chunk = values[start:end]

        if len(chunk) >= 10:

            features = calculate_features(
                chunk
            )

            rows.append(
                features + features
            )

        start = end

    if len(rows) < WINDOW_SIZE:
        raise ValueError(
            "Generic sensor data could not produce "
            "30 feature rows."
        )

    return pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    ).astype(
        np.float32
    ).reset_index(drop=True)


# ============================================================
# DELIMITER
# ============================================================

def detect_delimiter(contents):

    sample = contents[:20000]

    text = sample.decode(
        "utf-8",
        errors="ignore"
    )

    counts = {
        ",": text.count(","),
        ";": text.count(";"),
        "\t": text.count("\t"),
    }

    return max(
        counts,
        key=counts.get
    )


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(contents):

    delimiter = detect_delimiter(
        contents
    )

    print()
    print(
        "Detected delimiter:",
        repr(delimiter)
    )

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    try:

        df_header = pd.read_csv(
            io.BytesIO(contents),
            sep=delimiter,
            header=0,
            engine="python"
        )

        print()
        print("[CSV HEADER CHECK]")
        print("Shape:", df_header.shape)
        print("Columns:", list(df_header.columns))

        if not df_header.empty:

            # ENGINEERED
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
                    df_header
                )

            # MULTI MEASUREMENT
            multi_features = (
                raw_multi_measurement_csv_to_features(
                    df_header
                )
            )

            if (
                multi_features is not None
                and
                len(multi_features) >= WINDOW_SIZE
            ):

                print(
                    "FORMAT: multi-measurement X/Y"
                )

                return (
                    multi_features,
                    len(df_header),
                    "multi_measurement",
                    df_header
                )

            # NAMED X/Y
            try:

                x_column, y_column = (
                    find_xy_columns(df_header)
                )

                print(
                    "FORMAT: header-based X/Y"
                )

                row = acc_csv_to_one_feature_row(
                    df_header
                )

                features = pd.DataFrame(
                    [row],
                    columns=FEATURE_COLUMNS
                )

                return (
                    features,
                    len(df_header),
                    "single_acc_measurement",
                    df_header
                )

            except ValueError:
                pass

    except Exception as e:

        print(
            "Header parser failed:",
            repr(e)
        )

    # --------------------------------------------------------
    # HEADERLESS
    # --------------------------------------------------------

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            sep=delimiter,
            header=None,
            engine="python"
        )

        print()
        print("[HEADERLESS CHECK]")
        print("Shape:", raw_df.shape)

        numeric_df = raw_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        numeric_columns = []

        required_count = max(
            10,
            int(len(raw_df) * 0.70)
        )

        for column in numeric_df.columns:

            valid_count = int(
                numeric_df[column]
                .notna()
                .sum()
            )

            if valid_count >= required_count:
                numeric_columns.append(column)

        print(
            "Numeric columns:",
            numeric_columns
        )

        if len(numeric_columns) >= 2:

            varying = []

            for column in numeric_columns:

                values = (
                    numeric_df[column]
                    .dropna()
                )

                if (
                    len(values) >= 10
                    and
                    values.nunique() > 1
                ):
                    varying.append(column)

            if len(varying) >= 2:

                x_column = varying[-2]
                y_column = varying[-1]

                print(
                    "Selected X:",
                    x_column
                )

                print(
                    "Selected Y:",
                    y_column
                )

                clean_df = pd.DataFrame({
                    "x":
                        numeric_df[x_column],

                    "y":
                        numeric_df[y_column]
                })

                row = acc_csv_to_one_feature_row(
                    clean_df
                )

                features = pd.DataFrame(
                    [row],
                    columns=FEATURE_COLUMNS
                )

                return (
                    features,
                    len(raw_df),
                    "headerless_acc_measurement",
                    raw_df
                )

        if len(numeric_columns) == 1:

            clean_df = pd.DataFrame({
                "sensor":
                    numeric_df[
                        numeric_columns[0]
                    ]
            })

            features = (
                generic_sensor_to_features(
                    clean_df
                )
            )

            return (
                features,
                len(raw_df),
                "generic_sensor",
                raw_df
            )

    except Exception as e:

        print(
            "Headerless parser failed:",
            repr(e)
        )

    raise ValueError(
        "Could not identify CSV format."
    )


# ============================================================
# ZIP READER
# ============================================================

def read_zip_acc_files(contents):

    file_items = []

    with zipfile.ZipFile(
        io.BytesIO(contents),
        "r"
    ) as archive:

        for name in archive.namelist():

            if name.lower().endswith(".csv"):

                data = archive.read(name)

                basename = Path(name).name

                if basename.lower().startswith(
                    "acc"
                ):

                    file_items.append(
                        (basename, data)
                    )

    if len(file_items) < WINDOW_SIZE:

        raise ValueError(
            f"ZIP contains only {len(file_items)} "
            f"ACC CSV files. At least "
            f"{WINDOW_SIZE} are required."
        )

    features = multiple_acc_files_to_features(
        file_items
    )

    return features


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(feature_df):

    data = feature_df[
        FEATURE_COLUMNS
    ].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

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

    normalized = (
        values
        -
        FEATURE_MEAN
    ) / FEATURE_STD

    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    normalized = normalized.astype(
        np.float32
    )

    print()
    print("NORMALIZED FEATURES")
    print("min :", float(normalized.min()))
    print("max :", float(normalized.max()))
    print("mean:", float(normalized.mean()))
    print("std :", float(normalized.std()))

    return normalized


# ============================================================
# SEQUENCES
# ============================================================

def create_sequences(normalized_features):

    n = len(normalized_features)

    if n < WINDOW_SIZE:

        raise ValueError(
            f"Only {n} feature rows available. "
            f"Model requires {WINDOW_SIZE}."
        )

    count = (
        n
        -
        WINDOW_SIZE
        +
        1
    )

    X = np.empty(
        (
            count,
            WINDOW_SIZE,
            NUM_FEATURES
        ),
        dtype=np.float32
    )

    for i in range(count):

        X[i] = normalized_features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# RUL INVERSE
# ============================================================

def inverse_log_rul(raw_predictions):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64
    )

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
            "Inspect the bearing and critical "
            "components before continued operation."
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

    values = feature_df[
        FEATURE_COLUMNS
    ].to_numpy(
        dtype=np.float64
    )

    return hashlib.sha256(
        values.tobytes()
    ).hexdigest()[:16]


# ============================================================
# ARRAY HASH
# ============================================================

def calculate_array_fingerprint(array):

    return hashlib.sha256(
        np.asarray(array)
        .astype(np.float32)
        .tobytes()
    ).hexdigest()[:16]


# ============================================================
# MC DROPOUT
# ============================================================

def mc_dropout_predictions(
    X,
    samples=20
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

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Calculate uncertainty in raw model space first.
    # Then transform each sample into RUL.
    # --------------------------------------------------------

    latest_raw = mc_raw[:, -1]

    raw_mean = float(
        np.mean(latest_raw)
    )

    raw_std = float(
        np.std(latest_raw)
    )

    latest_rul = inverse_log_rul(
        latest_raw
    )

    mean_rul = float(
        np.mean(latest_rul)
    )

    std_rul = float(
        np.std(latest_rul)
    )

    confidence = (
        100.0
        /
        (
            1.0
            +
            std_rul /
            max(mean_rul, 1.0)
        )
    )

    confidence = float(
        np.clip(
            confidence,
            0.0,
            99.9
        )
    )

    if std_rul < 10:
        level = "LOW"

    elif std_rul < 30:
        level = "MEDIUM"

    else:
        level = "HIGH"

    return {

        "available": True,

        "confidence_percentage":
            round(
                confidence,
                2
            ),

        "prediction_std":
            round(
                std_rul,
                2
            ),

        "raw_prediction_std":
            round(
                raw_std,
                6
            ),

        "mean_rul":
            round(
                mean_rul,
                2
            ),

        "uncertainty_level":
            level,

        "mc_samples":
            20,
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
            "Recommendations":
                "Upload equipment sensor data first.",
        }

    return {

        "available": True,

        "Risk_Level":
            LAST_RESULT["risk"],

        "Recommendations":
            LAST_RESULT[
                "maintenance_recommendation"
            ],

        "Predicted_RUL":
            LAST_RESULT[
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

        # ----------------------------------------------------
        # Use tensors to avoid the Keras structure warning.
        # ----------------------------------------------------

        background_tensor = tf.convert_to_tensor(
            background,
            dtype=tf.float32
        )

        X_tensor = tf.convert_to_tensor(
            X,
            dtype=tf.float32
        )

        explainer = shap.GradientExplainer(
            model,
            background_tensor
        )

        shap_values = (
            explainer.shap_values(
                X_tensor
            )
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

                "feature":
                    feature,

                "mean_abs_shap":
                    round(
                        float(importance),
                        6
                    ),
            })

        results.sort(
            key=lambda item:
                item["mean_abs_shap"],
            reverse=True
        )

        return results

    except Exception as e:

        print(
            "SHAP ERROR:",
            repr(e)
        )

        # ----------------------------------------------------
        # Gradient fallback
        # ----------------------------------------------------

        try:

            X_tensor = tf.convert_to_tensor(
                LAST_X[-1:],
                dtype=tf.float32
            )

            with tf.GradientTape() as tape:

                tape.watch(
                    X_tensor
                )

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

                    "feature":
                        feature,

                    "mean_abs_shap":
                        round(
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
            detail=
                "Training feature statistics "
                "are not loaded."
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    filename = file.filename.lower()

    if not (
        filename.endswith(".csv")
        or
        filename.endswith(".zip")
    ):

        raise HTTPException(
            status_code=400,
            detail=
                "Upload a CSV or ZIP file."
        )

    try:

        contents = await file.read()

        if not contents:

            raise ValueError(
                "Uploaded file is empty."
            )

        file_hash = calculate_file_hash(
            contents
        )

        print()
        print("=" * 90)
        print("DYNAMIC RUL PREDICTION V10")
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
        # INPUT PROCESSING
        # ====================================================

        if filename.endswith(".zip"):

            feature_df = read_zip_acc_files(
                contents
            )

            input_rows = len(feature_df)

            detected_format = (
                "multiple_acc_zip"
            )

            raw_dataframe = pd.DataFrame()

        else:

            (
                feature_df,
                input_rows,
                detected_format,
                raw_dataframe
            ) = read_uploaded_csv(
                contents
            )

        LAST_RAW_DF = (
            raw_dataframe.copy()
        )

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
        # FEATURE SUMMARY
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
        # REQUIRE 30 TIMESTEPS
        # ====================================================

        if len(feature_df) < WINDOW_SIZE:

            raise ValueError(

                f"The uploaded data produced only "
                f"{len(feature_df)} feature timestep(s).\n\n"

                f"The Hybrid Transformer-BiLSTM model "
                f"requires {WINDOW_SIZE} chronological "
                f"timesteps.\n\n"

                f"For raw IEEE acceleration data, upload "
                f"at least {WINDOW_SIZE} acc_*.csv "
                f"measurement files together, preferably "
                f"inside a ZIP file."
            )

        # ====================================================
        # NORMALIZE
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
        # SEQUENCE FINGERPRINT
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
        # RUL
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

        if len(predictions) > 1:

            trend = float(
                predictions[-1]
                -
                predictions[0]
            )

        else:

            trend = 0.0

        risk = calculate_risk(
            final_rul
        )

        recommendation = (
            maintenance_recommendation(
                final_rul
            )
        )

        sensor_data = (
            build_sensor_chart(
                feature_df
            )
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
        # SAVE LAST RESULT
        # ====================================================

        LAST_RESULT = result

        # ====================================================
        # CONSOLE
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

        print("=" * 90)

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
                f"Prediction failed: "
                f"{str(e)}"
            )
        )