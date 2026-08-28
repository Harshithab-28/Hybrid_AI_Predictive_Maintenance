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
# RUL TRANSFORMATION
#
# V4 training uses normalized logarithmic RUL.
#
# target = log1p(RUL) / log1p(TRAIN_RUL_MAX)
#
# Therefore:
#
# RUL = expm1(prediction * log1p(TRAIN_RUL_MAX))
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
    print("Model input :", model.input_shape)
    print("Model output:", model.output_shape)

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

    print("\nTraining statistics loaded.")
    print("Mean shape:", FEATURE_MEAN.shape)
    print("Std shape :", FEATURE_STD.shape)
    print("RUL max   :", TRAIN_RUL_MAX)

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
        "preprocessing": "dynamic",
        "shap_available": True,
        "uncertainty_available": True,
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
        "model_input_shape": (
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
        "supported_formats": [
            "engineered 20-feature CSV",
            "raw X/Y CSV",
            "multi-measurement CSV",
            "IEEE PHM 2012 semicolon raw CSV",
            "generic numeric CSV",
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

    if len(values) < 2:
        raise ValueError(
            "Not enough valid sensor values."
        )

    mean = np.mean(values)

    std = np.std(values)

    rms = np.sqrt(
        np.mean(values ** 2)
    )

    minimum = np.min(values)

    maximum = np.max(values)

    peak_to_peak = (
        maximum - minimum
    )

    abs_mean = np.mean(
        np.abs(values)
    )

    if rms <= 1e-12:
        crest_factor = 0.0
    else:
        crest_factor = (
            np.max(np.abs(values))
            / rms
        )

    if std <= 1e-12:

        skewness = 0.0
        kurtosis = 0.0

    else:

        centered = values - mean

        skewness = (
            np.mean(centered ** 3)
            /
            (std ** 3)
        )

        kurtosis = (
            np.mean(centered ** 4)
            /
            (std ** 4)
        )

    return [
        float(mean),
        float(std),
        float(rms),
        float(minimum),
        float(maximum),
        float(peak_to_peak),
        float(abs_mean),
        float(crest_factor),
        float(skewness),
        float(kurtosis),
    ]


# ============================================================
# COLUMN NORMALIZATION
# ============================================================

def normalized_column_map(df):

    return {
        str(column).strip().lower(): column
        for column in df.columns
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
            "Engineered CSV contains no valid rows."
        )

    return output.reset_index(drop=True)


# ============================================================
# FIND SENSOR COLUMNS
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

    if (
        x_column is not None
        and
        y_column is not None
    ):

        print(
            "Detected X column:",
            x_column
        )

        print(
            "Detected Y column:",
            y_column
        )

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
        "bearing_id",
    }

    usable = []

    for column in numeric_columns:

        name = str(
            column
        ).strip().lower()

        if name not in ignored_names:
            usable.append(column)

    if len(usable) >= 2:

        x_column = usable[-2]
        y_column = usable[-1]

        print(
            "Using numeric fallback:"
        )

        print(
            "X column:",
            x_column
        )

        print(
            "Y column:",
            y_column
        )

        return (
            x_column,
            y_column
        )

    raise ValueError(
        "Could not identify two sensor columns."
    )


# ============================================================
# RAW SIGNAL → MANY FEATURE ROWS
#
# IMPORTANT FIX:
#
# The old code ALWAYS created exactly 30 feature rows.
# This caused exactly ONE model sequence.
#
# This version creates a reasonable number of temporal
# feature rows depending on the amount of raw data.
# ============================================================

def raw_signal_to_feature_rows(
    x,
    y,
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    valid = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[valid]
    y = y[valid]

    length = min(
        len(x),
        len(y)
    )

    x = x[:length]
    y = y[:length]

    print(
        "Valid paired sensor samples:",
        length
    )

    if length < 600:

        raise ValueError(
            f"Only {length} valid sensor samples found. "
            "At least 600 samples are required."
        )

    # --------------------------------------------------------
    # Select feature chunk size dynamically.
    #
    # Target roughly 60-120 feature rows.
    # --------------------------------------------------------

    target_rows = 100

    chunk_size = max(
        10,
        length // target_rows
    )

    number_of_rows = (
        length // chunk_size
    )

    rows = []

    for i in range(
        number_of_rows
    ):

        start = (
            i * chunk_size
        )

        end = (
            start + chunk_size
        )

        x_chunk = x[start:end]
        y_chunk = y[start:end]

        if (
            len(x_chunk) < 2
            or
            len(y_chunk) < 2
        ):
            continue

        row = (
            calculate_features(x_chunk)
            +
            calculate_features(y_chunk)
        )

        rows.append(row)

    if len(rows) < WINDOW_SIZE:

        raise ValueError(
            f"Only {len(rows)} feature rows were created. "
            f"The model needs at least {WINDOW_SIZE}."
        )

    feature_df = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    print(
        "Generated temporal feature rows:",
        len(feature_df)
    )

    return feature_df


# ============================================================
# RAW DATAFRAME → FEATURE ROWS
# ============================================================

def raw_dataframe_to_features(
    df,
    x_column=None,
    y_column=None,
):

    if (
        x_column is None
        or
        y_column is None
    ):

        x_column, y_column = (
            find_xy_columns(df)
        )

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    )

    return raw_signal_to_feature_rows(
        x.to_numpy(),
        y.to_numpy(),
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

            measurement_column = (
                column_map[name]
            )

            break

    if measurement_column is None:
        return None

    try:

        x_column, y_column = (
            find_xy_columns(df)
        )

    except Exception:

        return None

    rows = []

    grouped = df.groupby(
        measurement_column,
        sort=True
    )

    for _, group in grouped:

        try:

            x = pd.to_numeric(
                group[x_column],
                errors="coerce"
            ).to_numpy()

            y = pd.to_numeric(
                group[y_column],
                errors="coerce"
            ).to_numpy()

            valid = (
                np.isfinite(x)
                &
                np.isfinite(y)
            )

            x = x[valid]
            y = y[valid]

            if len(x) < 10:
                continue

            row = (
                calculate_features(x)
                +
                calculate_features(y)
            )

            rows.append(row)

        except Exception:
            continue

    if len(rows) < WINDOW_SIZE:

        return None

    return pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )


# ============================================================
# IEEE SEMICOLON RAW FORMAT
# ============================================================

def parse_ieee_semicolon_csv(
    contents
):

    df = pd.read_csv(
        io.BytesIO(contents),
        sep=";",
        header=None,
        engine="python",
    )

    if df.empty:

        raise ValueError(
            "IEEE CSV is empty."
        )

    print(
        "\nIEEE semicolon shape:",
        df.shape
    )

    if df.shape[1] < 2:

        raise ValueError(
            "IEEE CSV does not contain enough columns."
        )

    # --------------------------------------------------------
    # IEEE PHM acceleration files normally contain multiple
    # metadata columns followed by vibration channels.
    #
    # The last two columns are used as X/Y.
    # --------------------------------------------------------

    x_column = df.columns[-2]
    y_column = df.columns[-1]

    x = pd.to_numeric(
        df[x_column],
        errors="coerce"
    )

    y = pd.to_numeric(
        df[y_column],
        errors="coerce"
    )

    valid_fraction = (
        (
            x.notna()
            &
            y.notna()
        )
        .mean()
    )

    print(
        "IEEE numeric fraction:",
        float(valid_fraction)
    )

    if valid_fraction < 0.80:

        raise ValueError(
            "The last two IEEE columns are not "
            "valid numeric vibration channels."
        )

    return raw_signal_to_feature_rows(
        x.to_numpy(),
        y.to_numpy(),
    )


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(contents):

    # ========================================================
    # 1. ENGINEERED / NORMAL HEADER CSV
    # ========================================================

    try:

        df = pd.read_csv(
            io.BytesIO(contents),
            sep=",",
            header=0,
            engine="python",
        )

        print(
            "\nHeader CSV shape:",
            df.shape
        )

        if not df.empty:

            # ------------------------------------------------
            # Engineered 20-feature CSV
            # ------------------------------------------------

            if is_engineered_feature_csv(df):

                print(
                    "\nDetected engineered 20-feature CSV."
                )

                features = (
                    engineered_csv_to_features(df)
                )

                return (
                    features,
                    len(df)
                )

            # ------------------------------------------------
            # Multi-measurement CSV
            # ------------------------------------------------

            multi_features = (
                raw_multi_measurement_csv_to_features(
                    df
                )
            )

            if (
                multi_features is not None
                and
                len(multi_features) >= WINDOW_SIZE
            ):

                print(
                    "\nDetected multi-measurement CSV."
                )

                return (
                    multi_features,
                    len(df)
                )

            # ------------------------------------------------
            # Named X/Y CSV
            # ------------------------------------------------

            try:

                x_column, y_column = (
                    find_xy_columns(df)
                )

                print(
                    "\nDetected header-based "
                    "sensor CSV."
                )

                features = (
                    raw_dataframe_to_features(
                        df,
                        x_column,
                        y_column,
                    )
                )

                return (
                    features,
                    len(df)
                )

            except Exception as e:

                print(
                    "Named sensor detection failed:",
                    repr(e)
                )

    except Exception as e:

        print(
            "Header CSV parsing failed:",
            repr(e)
        )

    # ========================================================
    # 2. IEEE PHM SEMICOLON
    # ========================================================

    try:

        print(
            "\nChecking IEEE PHM semicolon format..."
        )

        features = (
            parse_ieee_semicolon_csv(
                contents
            )
        )

        print(
            "IEEE format successfully parsed."
        )

        return (
            features,
            len(features)
        )

    except Exception as e:

        print(
            "IEEE parsing failed:",
            repr(e)
        )

    # ========================================================
    # 3. HEADERLESS COMMA CSV
    # ========================================================

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            header=None,
            sep=",",
            engine="python",
        )

        if raw_df.empty:

            raise ValueError(
                "CSV is empty."
            )

        print(
            "\nHeaderless CSV shape:",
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
                int(len(raw_df) * 0.80)
            ):

                numeric_columns.append(
                    column
                )

        if len(numeric_columns) < 2:

            raise ValueError(
                "Could not find two numeric columns."
            )

        x_column = numeric_columns[-2]
        y_column = numeric_columns[-1]

        print(
            "Headerless X column:",
            x_column
        )

        print(
            "Headerless Y column:",
            y_column
        )

        x = numeric_df[
            x_column
        ].to_numpy()

        y = numeric_df[
            y_column
        ].to_numpy()

        features = raw_signal_to_feature_rows(
            x,
            y,
        )

        return (
            features,
            len(raw_df)
        )

    except Exception as e:

        print(
            "Headerless CSV parsing failed:",
            repr(e)
        )

    # ========================================================
    # ERROR
    # ========================================================

    raise ValueError(
        "Could not identify the uploaded CSV format.\n\n"
        "Supported formats:\n"
        "1. Engineered 20-feature CSV\n"
        "2. Header-based X/Y CSV\n"
        "3. Multi-measurement CSV\n"
        "4. IEEE PHM 2012 semicolon CSV\n"
        "5. Headerless numeric X/Y CSV"
    )


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(feature_df):

    if (
        FEATURE_MEAN is None
        or
        FEATURE_STD is None
    ):

        raise RuntimeError(
            "Training feature statistics are not loaded."
        )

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
        neginf=0.0,
    )

    return normalized.astype(
        np.float32
    )


# ============================================================
# SEQUENCES
# ============================================================

def create_sequences(
    normalized_features
):

    n = len(
        normalized_features
    )

    if n < WINDOW_SIZE:

        raise ValueError(
            f"Only {n} feature rows were created. "
            f"At least {WINDOW_SIZE} are required."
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

    print(
        "Created model sequences:",
        X.shape
    )

    return X


# ============================================================
# INVERSE LOG RUL
# ============================================================

def inverse_log_rul(
    raw_predictions
):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64,
    )

    raw_predictions = np.nan_to_num(
        raw_predictions,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    # The model was trained with normalized log-RUL.
    raw_predictions = np.clip(
        raw_predictions,
        0.0,
        1.0,
    )

    predictions = np.expm1(
        raw_predictions
        *
        LOG_RUL_MAX
    )

    predictions = np.clip(
        predictions,
        0.0,
        TRAIN_RUL_MAX,
    )

    return predictions


# ============================================================
# RISK
# ============================================================

def calculate_risk(
    rul
):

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

def maintenance_recommendation(
    rul
):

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

def build_sensor_chart(
    feature_df
):

    rows = []

    for i, row in feature_df.iterrows():

        rows.append({
            "time": int(i + 1),

            "temperature": round(
                float(row["x_rms"]),
                4,
            ),

            "vibration": round(
                float(row["y_rms"]),
                4,
            ),

            "pressure": round(
                float(row["x_peak_to_peak"]),
                4,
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

    predictions = []

    for _ in range(samples):

        try:

            output = model(
                X,
                training=True,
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
                    verbose=0,
                )
                .reshape(-1)
            )

        predictions.append(
            output
        )

    return np.asarray(
        predictions,
        dtype=np.float64,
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

        mc_raw = (
            mc_dropout_predictions(
                LAST_X,
                samples=20,
            )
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
                    max(
                        mean_rul,
                        1.0,
                    )
                )
            )
        )

        confidence = float(
            np.clip(
                confidence,
                0.0,
                99.9,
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
                2,
            ),
            "prediction_std": round(
                std_rul,
                2,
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
            "\nRunning SHAP..."
        )

        explainer = (
            shap.GradientExplainer(
                model,
                background,
            )
        )

        shap_values = (
            explainer.shap_values(
                X
            )
        )

        if isinstance(
            shap_values,
            list
        ):

            shap_values = (
                shap_values[0]
            )

        shap_values = np.asarray(
            shap_values
        )

        if shap_values.ndim == 4:

            shap_values = np.squeeze(
                shap_values,
                axis=-1,
            )

        if shap_values.ndim != 3:

            raise ValueError(
                f"Unexpected SHAP shape: "
                f"{shap_values.shape}"
            )

        feature_importance = (
            np.mean(
                np.abs(shap_values),
                axis=(0, 1),
            )
        )

        results = []

        for feature, importance in zip(
            FEATURE_COLUMNS,
            feature_importance,
        ):

            results.append({
                "feature": feature,
                "mean_abs_shap": round(
                    float(importance),
                    6,
                ),
            })

        results.sort(
            key=lambda x:
                x["mean_abs_shap"],
            reverse=True,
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

            X_tensor = (
                tf.convert_to_tensor(
                    LAST_X[-1:],
                    dtype=tf.float32,
                )
            )

            with tf.GradientTape() as tape:

                tape.watch(
                    X_tensor
                )

                output = model(
                    X_tensor,
                    training=False,
                )

            gradients = tape.gradient(
                output,
                X_tensor,
            )

            importance = (
                tf.reduce_mean(
                    tf.abs(gradients),
                    axis=(0, 1),
                )
                .numpy()
            )

            results = []

            for feature, value in zip(
                FEATURE_COLUMNS,
                importance,
            ):

                results.append({
                    "feature": feature,
                    "mean_abs_shap": round(
                        float(value),
                        6,
                    ),
                })

            results.sort(
                key=lambda x:
                    x["mean_abs_shap"],
                reverse=True,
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
            detail="Model is not loaded.",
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
            ),
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected.",
        )

    if not file.filename.lower().endswith(
        ".csv"
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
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

        # ====================================================
        # PARSE CSV
        # ====================================================

        feature_df, input_rows = (
            read_uploaded_csv(
                contents
            )
        )

        LAST_FEATURE_DF = (
            feature_df.copy()
        )

        print(
            "\nFEATURE EXTRACTION"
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

        print(
            "Feature columns:",
            list(feature_df.columns)
        )

        if len(feature_df) < WINDOW_SIZE:

            raise ValueError(
                f"Only {len(feature_df)} feature rows "
                f"were generated. "
                f"At least {WINDOW_SIZE} are required."
            )

        # ====================================================
        # NORMALIZATION
        # ====================================================

        normalized = (
            normalize_features(
                feature_df
            )
        )

        print(
            "\nNORMALIZATION"
        )

        print(
            "Normalized shape:",
            normalized.shape
        )

        print(
            "Normalized mean:",
            float(normalized.mean())
        )

        print(
            "Normalized std:",
            float(normalized.std())
        )

        # ====================================================
        # SEQUENCES
        # ====================================================

        X = create_sequences(
            normalized
        )

        LAST_X = X.copy()

        print(
            "\nMODEL INPUT DEBUG"
        )

        print(
            "X shape:",
            X.shape
        )

        print(
            "X mean:",
            float(X.mean())
        )

        print(
            "X std:",
            float(X.std())
        )

        print(
            "X min:",
            float(X.min())
        )

        print(
            "X max:",
            float(X.max())
        )

        print(
            "First sequence:",
            X[0, 0, :]
        )

        print(
            "Last sequence:",
            X[-1, -1, :]
        )

        # ====================================================
        # MODEL
        # ====================================================

        raw_predictions = (
            model.predict(
                X,
                batch_size=64,
                verbose=0,
            )
            .reshape(-1)
        )

        print(
            "\nRAW MODEL OUTPUT"
        )

        print(
            "Raw min:",
            float(raw_predictions.min())
        )

        print(
            "Raw max:",
            float(raw_predictions.max())
        )

        print(
            "Raw mean:",
            float(raw_predictions.mean())
        )

        # ====================================================
        # REAL RUL
        # ====================================================

        predictions = (
            inverse_log_rul(
                raw_predictions
            )
        )

        print(
            "\nREAL RUL OUTPUT"
        )

        print(
            "RUL min:",
            float(predictions.min())
        )

        print(
            "RUL max:",
            float(predictions.max())
        )

        print(
            "RUL mean:",
            float(predictions.mean())
        )

        # ====================================================
        # CURRENT CONDITION
        #
        # LAST prediction represents latest temporal window.
        # ====================================================

        final_rul = float(
            predictions[-1]
        )

        average_rul = float(
            np.mean(predictions)
        )

        minimum_rul = float(
            np.min(predictions)
        )

        maximum_rul = float(
            np.max(predictions)
        )

        # ====================================================
        # TREND
        # ====================================================

        if len(predictions) >= 2:

            first_rul = float(
                predictions[0]
            )

            trend = (
                final_rul
                -
                first_rul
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

        sensor_data = (
            build_sensor_chart(
                feature_df
            )
        )

        # ====================================================
        # BASE RESULT
        # ====================================================

        result = {

            "success": True,

            "filename":
                file.filename,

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
                    2,
                ),

            "average_rul":
                round(
                    average_rul,
                    2,
                ),

            "minimum_rul":
                round(
                    minimum_rul,
                    2,
                ),

            "maximum_rul":
                round(
                    maximum_rul,
                    2,
                ),

            "prediction_trend":
                round(
                    trend,
                    2,
                ),

            "risk":
                risk,

            "maintenance_recommendation":
                recommendation,

            "predictions": [
                round(
                    float(value),
                    2,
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

        LAST_RESULT = result

        # ====================================================
        # UNCERTAINTY
        # ====================================================

        try:

            uncertainty_data = (
                uncertainty()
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

        LAST_RESULT = result

        # ====================================================
        # FINAL DEBUG
        # ====================================================

        print()
        print("=" * 80)
        print("FINAL RESULT")
        print("=" * 80)

        print(
            "Sequence count:",
            len(X)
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

        print("=" * 80)

        return result

    except ValueError as e:

        print(
            "\nPREDICTION ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception as e:

        print(
            "\nPREDICTION ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=500,
            detail=(
                f"Prediction failed: {str(e)}"
            ),
        )