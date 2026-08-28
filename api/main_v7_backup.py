from pathlib import Path
import io
import sys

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
# FEATURE STATISTICS
# ============================================================

FEATURE_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

FEATURE_MEAN_PATH = FEATURE_DIR / "feature_mean.npy"
FEATURE_STD_PATH = FEATURE_DIR / "feature_std.npy"


# ============================================================
# CONFIG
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

TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="7.0.0",
    description=(
        "IEEE PHM 2012 Dynamic RUL Prediction "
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
    print("=" * 70)
    print("STARTING IEEE PHM 2012 RUL API V7")
    print("=" * 70)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nMODEL:")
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

    if model.input_shape[-1] != NUM_FEATURES:
        raise ValueError(
            f"Model expects {model.input_shape[-1]} features, "
            f"but API expects {NUM_FEATURES}."
        )

    if model.input_shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"Model expects window {model.input_shape[1]}, "
            f"but API expects {WINDOW_SIZE}."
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
    # VALIDATION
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
    print("Mean shape:", FEATURE_MEAN.shape)
    print("Std shape :", FEATURE_STD.shape)

    print("TRAIN_RUL_MAX:", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX:", LOG_RUL_MAX)

    print()
    print("=" * 70)
    print("API READY")
    print("=" * 70)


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
        "sequence_method": (
            "30 consecutive measurement feature rows"
        ),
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
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "training_rul_max": TRAIN_RUL_MAX,
        "log_rul_max": LOG_RUL_MAX,
        "dynamic_csv_prediction": True,
        "shap_available": True,
        "uncertainty_available": True,
        "important_note": (
            "One acc_XXXXX.csv is one measurement. "
            "A 30-step model sequence requires 30 measurements."
        ),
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

    mean = np.mean(values)
    std = np.std(values)

    rms = np.sqrt(
        np.mean(values ** 2)
    )

    minimum = np.min(values)
    maximum = np.max(values)

    peak_to_peak = maximum - minimum

    abs_mean = np.mean(
        np.abs(values)
    )

    if rms == 0:
        crest_factor = 0.0
    else:
        crest_factor = (
            np.max(np.abs(values))
            / rms
        )

    if std == 0:
        skewness = 0.0
        kurtosis = 0.0
    else:

        centered = values - mean

        skewness = (
            np.mean(centered ** 3)
            / (std ** 3)
        )

        kurtosis = (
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

        output[feature] = pd.to_numeric(
            df[column_map[feature]],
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

    return output.reset_index(drop=True)


# ============================================================
# RAW X/Y DETECTION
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

        print("X column detected:", x_column)
        print("Y column detected:", y_column)

        return x_column, y_column

    # --------------------------------------------------------
    # Numeric fallback
    # --------------------------------------------------------

    numeric_columns = (
        df.select_dtypes(
            include=np.number
        ).columns.tolist()
    )

    ignored_names = {
        "measurement",
        "measurement_id",
        "file_id",
        "sample",
        "cycle",
        "time",
        "timestamp",
        "rul",
        "bearing",
    }

    usable = []

    for column in numeric_columns:

        if (
            str(column).strip().lower()
            not in ignored_names
        ):
            usable.append(column)

    if len(usable) >= 2:

        x_column = usable[-2]
        y_column = usable[-1]

        print(
            "X/Y detected using numeric fallback:"
        )

        print("X column:", x_column)
        print("Y column:", y_column)

        return x_column, y_column

    raise ValueError(
        "Could not identify X and Y vibration columns."
    )


# ============================================================
# ONE RAW MEASUREMENT → ONE FEATURE ROW
# ============================================================

def raw_measurement_to_feature_row(
    df,
    x_column=None,
    y_column=None,
):

    if x_column is None or y_column is None:

        x_column, y_column = find_xy_columns(df)

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    ).dropna().to_numpy(
        dtype=np.float64
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    ).dropna().to_numpy(
        dtype=np.float64
    )

    length = min(
        len(x),
        len(y)
    )

    if length < 10:

        raise ValueError(
            "Not enough X/Y sensor samples."
        )

    x = x[:length]
    y = y[:length]

    return (
        calculate_features(x)
        +
        calculate_features(y)
    )


# ============================================================
# RAW SINGLE ACC FILE
#
# IMPORTANT:
# One acc_XXXXX.csv = ONE measurement.
# We DO NOT split it into 30 fake measurements.
# ============================================================

def raw_single_csv_to_features(df):

    x_column, y_column = find_xy_columns(df)

    row = raw_measurement_to_feature_row(
        df,
        x_column,
        y_column
    )

    return pd.DataFrame(
        [row],
        columns=FEATURE_COLUMNS
    )


# ============================================================
# MULTI-MEASUREMENT CSV
# ============================================================

def raw_multi_measurement_csv_to_features(df):

    column_map = normalized_column_map(df)

    measurement_column = None

    for name in [
        "measurement",
        "measurement_id",
        "file_id",
        "sample",
        "cycle",
    ]:

        if name in column_map:

            measurement_column = column_map[name]
            break

    if measurement_column is None:
        return None

    try:

        x_column, y_column = find_xy_columns(df)

    except ValueError:

        return None

    rows = []
    measurement_ids = []

    grouped = df.groupby(
        measurement_column,
        sort=True
    )

    for measurement_id, group in grouped:

        try:

            row = raw_measurement_to_feature_row(
                group,
                x_column,
                y_column
            )

            rows.append(row)
            measurement_ids.append(
                measurement_id
            )

        except Exception as e:

            print(
                "Measurement skipped:",
                measurement_id,
                repr(e)
            )

    if len(rows) == 0:
        return None

    feature_df = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    feature_df.insert(
        0,
        "measurement",
        measurement_ids
    )

    return feature_df


# ============================================================
# READ CSV
# ============================================================

def read_uploaded_csv(contents):

    # ========================================================
    # STEP 1
    # Engineered CSV
    # ========================================================

    try:

        df_header = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=0
        )

        if not df_header.empty:

            if is_engineered_feature_csv(
                df_header
            ):

                print(
                    "\nDetected engineered "
                    "20-feature CSV."
                )

                features = engineered_csv_to_features(
                    df_header
                )

                return (
                    features,
                    len(df_header),
                    "engineered"
                )

    except Exception as e:

        print(
            "Engineered CSV detection:",
            repr(e)
        )

    # ========================================================
    # STEP 2
    # Header-based X/Y
    # ========================================================

    try:

        df_header = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=0
        )

        column_map = normalized_column_map(
            df_header
        )

        x_names = {
            "x",
            "x_axis",
            "xaxis",
            "vibration_x",
            "vibrationx",
            "acc_x",
            "acceleration_x",
            "horizontal",
            "horizontal_vibration",
        }

        y_names = {
            "y",
            "y_axis",
            "yaxis",
            "vibration_y",
            "vibrationy",
            "acc_y",
            "acceleration_y",
            "vertical",
            "vertical_vibration",
        }

        has_named_x = any(
            name in column_map
            for name in x_names
        )

        has_named_y = any(
            name in column_map
            for name in y_names
        )

        if has_named_x and has_named_y:

            print(
                "\nDetected header-based X/Y CSV."
            )

            multi = (
                raw_multi_measurement_csv_to_features(
                    df_header
                )
            )

            if multi is not None:

                return (
                    multi,
                    len(df_header),
                    "multi_measurement"
                )

            features = raw_single_csv_to_features(
                df_header
            )

            return (
                features,
                len(df_header),
                "single_measurement"
            )

    except Exception as e:

        print(
            "Header X/Y detection:",
            repr(e)
        )

    # ========================================================
    # STEP 3
    # IEEE PHM HEADERLESS SEMICOLON
    # ========================================================

    try:

        ieee_df = pd.read_csv(
            io.BytesIO(contents),
            sep=";",
            header=None,
            engine="python"
        )

        print(
            "\nChecking IEEE PHM semicolon format..."
        )

        print(
            "IEEE shape:",
            ieee_df.shape
        )

        if (
            not ieee_df.empty
            and ieee_df.shape[1] >= 5
        ):

            numeric_test = ieee_df.iloc[
                :, -2:
            ].apply(
                pd.to_numeric,
                errors="coerce"
            )

            valid_fraction = (
                numeric_test.notna()
                .all(axis=1)
                .mean()
            )

            if valid_fraction > 0.90:

                print(
                    "\nDetected IEEE PHM "
                    "headerless semicolon CSV."
                )

                clean_df = pd.DataFrame({
                    "x": pd.to_numeric(
                        ieee_df.iloc[:, -2],
                        errors="coerce"
                    ),
                    "y": pd.to_numeric(
                        ieee_df.iloc[:, -1],
                        errors="coerce"
                    ),
                })

                features = raw_single_csv_to_features(
                    clean_df
                )

                return (
                    features,
                    len(ieee_df),
                    "single_measurement"
                )

    except Exception as e:

        print(
            "IEEE semicolon detection:",
            repr(e)
        )

    # ========================================================
    # STEP 4
    # HEADERLESS COMMA
    # ========================================================

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            header=None,
            sep=",",
            engine="python"
        )

        print(
            "\nChecking headerless comma CSV..."
        )

        print(
            "Raw shape:",
            raw_df.shape
        )

        numeric_df = raw_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        numeric_columns = []

        for column in numeric_df.columns:

            valid_count = (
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
            "Headerless numeric columns:"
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
            clean_df
        )

        return (
            features,
            len(raw_df),
            "single_measurement"
        )

    except Exception as e:

        print(
            "Headerless comma detection:",
            repr(e)
        )

    raise ValueError(
        "Could not identify the uploaded CSV format."
    )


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

    for column in FEATURE_COLUMNS:

        if data[column].isna().all():

            data[column] = 0.0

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
        neginf=0.0
    )

    return normalized.astype(
        np.float32
    )


# ============================================================
# SEQUENCE CREATION
# ============================================================

def create_sequences(normalized_features):

    n = len(normalized_features)

    if n < WINDOW_SIZE:

        return np.empty(
            (
                0,
                WINDOW_SIZE,
                NUM_FEATURES
            ),
            dtype=np.float32
        )

    number_of_sequences = (
        n - WINDOW_SIZE + 1
    )

    X = np.empty(
        (
            number_of_sequences,
            WINDOW_SIZE,
            NUM_FEATURES
        ),
        dtype=np.float32
    )

    for i in range(number_of_sequences):

        X[i] = normalized_features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# SINGLE-MEASUREMENT PREDICTION
#
# The model requires 30 steps.
#
# If only ONE measurement is uploaded,
# we cannot create a genuine 30-measurement sequence.
#
# We therefore use the same measurement repeated only as a
# compatibility fallback and clearly report this.
#
# This is NOT used when a real 30+ measurement CSV is given.
# ============================================================

def create_single_measurement_fallback(
    normalized_features
):

    if len(normalized_features) != 1:

        raise ValueError(
            "Expected exactly one feature row."
        )

    repeated = np.repeat(
        normalized_features,
        WINDOW_SIZE,
        axis=0
    )

    return repeated.reshape(
        1,
        WINDOW_SIZE,
        NUM_FEATURES
    ).astype(
        np.float32
    )


# ============================================================
# RUL INVERSE TRANSFORMATION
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
    samples=20
):

    predictions = []

    for _ in range(samples):

        try:

            output = model(
                X,
                training=True
            )

        except Exception:

            output = model(
                X,
                training=False
            )

        output = (
            output
            .numpy()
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

        mc_raw = mc_dropout_predictions(
            LAST_X,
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

        if shap_values.ndim == 4:

            shap_values = np.squeeze(
                shap_values,
                axis=-1
            )

        if shap_values.ndim != 3:

            raise ValueError(
                f"Unexpected SHAP shape: "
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
            key=lambda x: x[
                "mean_abs_shap"
            ],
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
        # Gradient fallback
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

            gradients = tape.gradient(
                output,
                X_tensor
            )

            importance = tf.reduce_mean(
                tf.abs(gradients),
                axis=(0, 1)
            ).numpy()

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
                key=lambda x: x[
                    "mean_abs_shap"
                ],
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

    if FEATURE_MEAN is None:

        raise HTTPException(
            status_code=500,
            detail="Feature statistics are not loaded."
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
        # READ
        # ====================================================

        contents = await file.read()

        if not contents:

            raise ValueError(
                "Uploaded file is empty."
            )

        print()
        print("=" * 70)
        print("DYNAMIC RUL PREDICTION V7")
        print("=" * 70)

        print(
            "Filename:",
            file.filename
        )

        print(
            "Uploaded bytes:",
            len(contents)
        )

        # ====================================================
        # CSV → FEATURES
        # ====================================================

        (
            feature_df,
            input_rows,
            input_type
        ) = read_uploaded_csv(
            contents
        )

        LAST_FEATURE_DF = feature_df.copy()

        print(
            "\nInput type:",
            input_type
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
        # NORMALIZE
        # ====================================================

        normalized = normalize_features(
            feature_df
        )

        # ====================================================
        # REAL SEQUENCES
        # ====================================================

        X = create_sequences(
            normalized
        )

        compatibility_fallback = False

        # ----------------------------------------------------
        # If only one measurement exists
        # ----------------------------------------------------

        if len(X) == 0:

            if len(feature_df) == 1:

                print()
                print(
                    "WARNING:"
                )

                print(
                    "Only one measurement was uploaded."
                )

                print(
                    "Creating compatibility sequence "
                    "by repeating this measurement."
                )

                X = create_single_measurement_fallback(
                    normalized
                )

                compatibility_fallback = True

            else:

                raise ValueError(
                    f"Only {len(feature_df)} feature rows "
                    f"were created. "
                    f"The model requires at least "
                    f"{WINDOW_SIZE} real measurements."
                )

        LAST_X = X.copy()

        # ====================================================
        # INPUT DEBUG
        # ====================================================

        print()
        print("=" * 70)
        print("INPUT DEBUG")
        print("=" * 70)

        print(
            "Model input shape:",
            X.shape
        )

        print(
            "Input mean:",
            float(X.mean())
        )

        print(
            "Input std:",
            float(X.std())
        )

        print(
            "Input min:",
            float(X.min())
        )

        print(
            "Input max:",
            float(X.max())
        )

        print(
            "Compatibility fallback:",
            compatibility_fallback
        )

        print("=" * 70)

        # ====================================================
        # MODEL
        # ====================================================

        raw_predictions = (
            model.predict(
                X,
                batch_size=64,
                verbose=0
            )
            .reshape(-1)
        )

        print()
        print(
            "RAW MODEL OUTPUT:"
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

        # ====================================================
        # REAL RUL
        # ====================================================

        predictions = inverse_log_rul(
            raw_predictions
        )

        print()
        print(
            "REAL RUL:"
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
        # RESULT
        # ====================================================

        result = {

            "success": True,

            "filename":
                file.filename,

            "model":
                "Hybrid Transformer-BiLSTM V4",

            "dataset":
                "IEEE PHM 2012",

            "input_type":
                input_type,

            "input_rows":
                int(input_rows),

            "feature_rows":
                int(len(feature_df)),

            "sequence_count":
                int(len(X)),

            "window_size":
                WINDOW_SIZE,

            "compatibility_fallback":
                compatibility_fallback,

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

            "shap_available":
                True,
        }

        LAST_RESULT = result

        # ====================================================
        # UNCERTAINTY
        # ====================================================

        try:

            uncertainty_data = uncertainty()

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

        LAST_RESULT = result

        # ====================================================
        # FINAL LOG
        # ====================================================

        print()
        print("=" * 70)
        print("FINAL RESULT")
        print("=" * 70)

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
            "Recommendation:",
            recommendation
        )

        print(
            "Sequences:",
            len(X)
        )

        print(
            "Fallback:",
            compatibility_fallback
        )

        print("=" * 70)

        return result

    except ValueError as e:

        print(
            "\nPREDICTION ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        print(
            "\nPREDICTION ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )