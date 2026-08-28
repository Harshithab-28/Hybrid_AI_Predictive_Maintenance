from pathlib import Path
import io
import sys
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
# MODEL / FEATURE PATHS
# ============================================================

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
    / "hybrid_transformer_bilstm_ieee_improved_v4.keras"
)

FEATURE_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

FEATURE_MEAN_PATH = FEATURE_DIR / "feature_mean.npy"
FEATURE_STD_PATH = FEATURE_DIR / "feature_std.npy"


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

TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="9.0.0",
    description=(
        "IEEE PHM 2012 RUL prediction using "
        "Hybrid Transformer-BiLSTM V4"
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
# GLOBAL STATE
# ============================================================

model = None
FEATURE_MEAN = None
FEATURE_STD = None

LAST_RESULT = None
LAST_X = None
LAST_FEATURE_DF = None


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def load_resources():

    global model
    global FEATURE_MEAN
    global FEATURE_STD

    print("\n" + "=" * 75)
    print("STARTING PREDICTIVE MAINTENANCE API V9")
    print("=" * 75)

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
    # MODEL SHAPE VALIDATION
    # --------------------------------------------------------

    if len(model.input_shape) != 3:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )

    if model.input_shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"Model requires {model.input_shape[1]} timesteps, "
            f"but API is configured for {WINDOW_SIZE}."
        )

    if model.input_shape[2] != NUM_FEATURES:
        raise ValueError(
            f"Model requires {model.input_shape[2]} features, "
            f"but API is configured for {NUM_FEATURES}."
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
    # STATISTICS VALIDATION
    # --------------------------------------------------------

    if FEATURE_MEAN.shape != (NUM_FEATURES,):
        raise ValueError(
            f"Invalid feature_mean shape: "
            f"{FEATURE_MEAN.shape}"
        )

    if FEATURE_STD.shape != (NUM_FEATURES,):
        raise ValueError(
            f"Invalid feature_std shape: "
            f"{FEATURE_STD.shape}"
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

    print("\nFeature statistics loaded.")
    print("Mean shape:", FEATURE_MEAN.shape)
    print("Std shape :", FEATURE_STD.shape)

    print("\nRUL configuration:")
    print("TRAIN_RUL_MAX:", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX  :", LOG_RUL_MAX)

    print("\n" + "=" * 75)
    print("API READY")
    print("=" * 75)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "running",
        "version": "9.0.0",
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",

        "window_size": WINDOW_SIZE,
        "features": NUM_FEATURES,

        "model_loaded": model is not None,

        "feature_statistics_loaded": (
            FEATURE_MEAN is not None
            and FEATURE_STD is not None
        ),

        "prediction": True,
        "shap": True,
        "uncertainty": True,
        "risk_assessment": True,
        "maintenance_recommendation": True,

        "supported_files": [
            "CSV",
            "ZIP"
        ],

        "sequence_requirement": (
            "30 real measurement feature rows "
            "are required for a genuine sequence."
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
        "uncertainty_available": True,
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

        "features": FEATURE_COLUMNS,

        "endpoints": [
            "/predict",
            "/shap",
            "/uncertainty",
            "/maintenance",
            "/health",
            "/info",
        ],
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

    if len(values) < 10:
        raise ValueError(
            "At least 10 valid sensor samples are required."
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

    if rms > 0:

        crest_factor = (
            np.max(np.abs(values)) / rms
        )

    else:

        crest_factor = 0.0

    if std > 1e-12:

        centered = values - mean

        skewness = (
            np.mean(centered ** 3)
            / (std ** 3)
        )

        kurtosis = (
            np.mean(centered ** 4)
            / (std ** 4)
        )

    else:

        skewness = 0.0
        kurtosis = 0.0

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
# COLUMN HELPERS
# ============================================================

def normalized_column_map(df):

    return {
        str(column).strip().lower(): column
        for column in df.columns
    }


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

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    ignored = {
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

    usable = [

        column

        for column in numeric_columns

        if str(column).strip().lower()
        not in ignored
    ]

    if len(usable) >= 2:

        return usable[-2], usable[-1]

    raise ValueError(
        "Could not identify X and Y vibration columns."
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
# SINGLE ACC CSV
# ============================================================

def parse_single_acc_csv(
    contents,
    filename="acc.csv"
):

    # --------------------------------------------------------
    # IEEE PHM SEMICOLON FORMAT
    # --------------------------------------------------------

    try:

        ieee_df = pd.read_csv(
            io.BytesIO(contents),
            sep=";",
            header=None,
            engine="python"
        )

        if ieee_df.shape[1] >= 5:

            test = ieee_df.iloc[:, -2:].apply(
                pd.to_numeric,
                errors="coerce"
            )

            valid_fraction = (
                test.notna()
                .all(axis=1)
                .mean()
            )

            if valid_fraction >= 0.90:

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

                row = raw_measurement_to_feature_row(
                    clean_df,
                    "x",
                    "y"
                )

                return row, len(ieee_df)

    except Exception:

        pass

    # --------------------------------------------------------
    # HEADER CSV
    # --------------------------------------------------------

    try:

        df = pd.read_csv(
            io.BytesIO(contents),
            header=0
        )

        x_column, y_column = find_xy_columns(df)

        row = raw_measurement_to_feature_row(
            df,
            x_column,
            y_column
        )

        return row, len(df)

    except Exception:

        pass

    # --------------------------------------------------------
    # HEADERLESS CSV
    # --------------------------------------------------------

    try:

        raw_df = pd.read_csv(
            io.BytesIO(contents),
            header=None,
            sep=",",
            engine="python"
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
                f"Could not identify X/Y columns in "
                f"{filename}."
            )

        x_column = numeric_columns[-2]
        y_column = numeric_columns[-1]

        clean_df = pd.DataFrame({

            "x": numeric_df[x_column],

            "y": numeric_df[y_column],

        })

        row = raw_measurement_to_feature_row(
            clean_df,
            "x",
            "y"
        )

        return row, len(raw_df)

    except Exception as e:

        raise ValueError(
            f"Could not parse {filename}: {e}"
        )


# ============================================================
# ZIP → FEATURES
# ============================================================

def zip_to_features(contents):

    try:

        archive = zipfile.ZipFile(
            io.BytesIO(contents)
        )

    except zipfile.BadZipFile:

        raise ValueError(
            "Uploaded file is not a valid ZIP archive."
        )

    names = []

    for name in archive.namelist():

        if name.endswith("/"):

            continue

        filename = Path(name).name

        if (
            filename.lower().startswith("acc_")
            and filename.lower().endswith(".csv")
        ):

            names.append(name)

    def sort_key(name):

        try:

            return int(
                Path(name).stem.split("_")[-1]
            )

        except Exception:

            return 999999999

    names.sort(
        key=sort_key
    )

    if len(names) == 0:

        raise ValueError(
            "ZIP does not contain acc_XXXXX.csv files."
        )

    rows = []
    measurement_names = []
    total_input_rows = 0

    for archive_name in names:

        filename = Path(
            archive_name
        ).name

        try:

            file_bytes = archive.read(
                archive_name
            )

            row, input_rows = parse_single_acc_csv(
                file_bytes,
                filename
            )

            rows.append(row)

            measurement_names.append(
                filename
            )

            total_input_rows += input_rows

        except Exception as e:

            print(
                f"Skipping {filename}: {e}"
            )

    if len(rows) == 0:

        raise ValueError(
            "No valid measurements found in ZIP."
        )

    feature_df = pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )

    feature_df.insert(
        0,
        "measurement",
        measurement_names
    )

    if len(feature_df) < WINDOW_SIZE:

        raise ValueError(
            f"ZIP contains {len(feature_df)} "
            f"valid measurements. "
            f"At least {WINDOW_SIZE} are required."
        )

    return (
        feature_df,
        total_input_rows,
        "zip_measurements"
    )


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
            "Missing engineered features: "
            +
            ", ".join(missing)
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

    return output.reset_index(
        drop=True
    )


# ============================================================
# READ CSV
# ============================================================

def read_uploaded_csv(contents):

    # --------------------------------------------------------
    # ENGINEERED CSV
    # --------------------------------------------------------

    try:

        df = pd.read_csv(
            io.BytesIO(contents),
            header=0
        )

        if is_engineered_feature_csv(df):

            features = engineered_csv_to_features(
                df
            )

            return (
                features,
                len(df),
                "engineered"
            )

    except Exception as e:

        print(
            "Engineered CSV check:",
            e
        )

    # --------------------------------------------------------
    # MULTI-MEASUREMENT CSV
    # --------------------------------------------------------

    try:

        df = pd.read_csv(
            io.BytesIO(contents),
            header=0
        )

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

        if measurement_column is not None:

            x_column, y_column = find_xy_columns(
                df
            )

            rows = []
            ids = []

            for measurement_id, group in df.groupby(
                measurement_column,
                sort=True
            ):

                try:

                    row = raw_measurement_to_feature_row(
                        group,
                        x_column,
                        y_column
                    )

                    rows.append(row)
                    ids.append(measurement_id)

                except Exception as e:

                    print(
                        "Measurement skipped:",
                        measurement_id,
                        e
                    )

            if rows:

                feature_df = pd.DataFrame(
                    rows,
                    columns=FEATURE_COLUMNS
                )

                feature_df.insert(
                    0,
                    "measurement",
                    ids
                )

                return (
                    feature_df,
                    len(df),
                    "multi_measurement"
                )

    except Exception as e:

        print(
            "Multi-measurement check:",
            e
        )

    # --------------------------------------------------------
    # SINGLE RAW CSV
    # --------------------------------------------------------

    try:

        row, input_rows = parse_single_acc_csv(
            contents,
            "uploaded.csv"
        )

        features = pd.DataFrame(
            [row],
            columns=FEATURE_COLUMNS
        )

        return (
            features,
            input_rows,
            "single_measurement"
        )

    except Exception as e:

        raise ValueError(
            f"Could not identify CSV format: {e}"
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

            data[column] = data[column].fillna(
                data[column].median()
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

def create_sequences(features):

    n = len(features)

    if n < WINDOW_SIZE:

        return np.empty(
            (
                0,
                WINDOW_SIZE,
                NUM_FEATURES
            ),
            dtype=np.float32
        )

    count = n - WINDOW_SIZE + 1

    X = np.empty(
        (
            count,
            WINDOW_SIZE,
            NUM_FEATURES
        ),
        dtype=np.float32
    )

    for i in range(count):

        X[i] = features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# SINGLE FILE COMPATIBILITY MODE
# ============================================================

def create_single_measurement_fallback(features):

    if len(features) != 1:

        raise ValueError(
            "Single measurement fallback requires one row."
        )

    repeated = np.repeat(
        features,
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
# RUL INVERSE
# ============================================================

def inverse_log_rul(raw_predictions):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64
    )

    raw_predictions = np.nan_to_num(
        raw_predictions,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    raw_predictions = np.clip(
        raw_predictions,
        0.0,
        1.0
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
            "Inspect the bearing and critical components."
        )

    if rul <= 50:

        return (
            "Maintenance should be scheduled soon. "
            "Inspect vibration levels and bearing condition."
        )

    if rul <= 100:

        return (
            "Continue monitoring the equipment and "
            "schedule preventive inspection."
        )

    return (
        "Equipment condition appears healthy. "
        "Continue routine condition monitoring."
    )


# ============================================================
# SENSOR CHART
# ============================================================

def build_sensor_chart(feature_df):

    result = []

    for i, row in feature_df.iterrows():

        result.append({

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

    return result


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

def calculate_uncertainty(X):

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
        /
        (
            1.0
            +
            std_rul
            /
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

        return calculate_uncertainty(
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

        X = LAST_X[-1:].astype(
            np.float32
        )

        # Use a zero baseline so SHAP works
        # even when only one sequence exists.
        background = np.zeros(
            (
                1,
                WINDOW_SIZE,
                NUM_FEATURES
            ),
            dtype=np.float32
        )

        print("\nCalculating SHAP...")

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

        print(
            "SHAP shape:",
            shap_values.shape
        )

        # Some SHAP versions return:
        # (samples, timesteps, features, outputs)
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

        # Calculate mean absolute SHAP importance
        # across samples and time steps.
        importance = np.mean(
            np.abs(shap_values),
            axis=(0, 1)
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
                    10
                ),

            })

        results.sort(
            key=lambda item:
            item["mean_abs_shap"],
            reverse=True
        )

        print(
            "\nSHAP TOP FEATURES:"
        )

        for item in results[:5]:

            print(
                item["feature"],
                ":",
                item["mean_abs_shap"]
            )

        return results

    except Exception as e:

        print(
            "SHAP ERROR:",
            repr(e)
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
        or FEATURE_STD is None
    ):

        raise HTTPException(
            status_code=500,
            detail=(
                "Feature statistics are not loaded."
            )
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    filename = file.filename.lower()

    if not (
        filename.endswith(".csv")
        or filename.endswith(".zip")
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Upload a CSV or ZIP file."
            )
        )

    try:

        contents = await file.read()

        if not contents:

            raise ValueError(
                "Uploaded file is empty."
            )

        print("\n" + "=" * 75)
        print("NEW PREDICTION")
        print("=" * 75)

        print(
            "Filename:",
            file.filename
        )

        print(
            "Bytes:",
            len(contents)
        )

        # ----------------------------------------------------
        # READ INPUT
        # ----------------------------------------------------

        if filename.endswith(".zip"):

            (
                feature_df,
                input_rows,
                input_type
            ) = zip_to_features(
                contents
            )

        else:

            (
                feature_df,
                input_rows,
                input_type
            ) = read_uploaded_csv(
                contents
            )

        LAST_FEATURE_DF = feature_df.copy()

        print(
            "Input type:",
            input_type
        )

        print(
            "Feature rows:",
            len(feature_df)
        )

        # ----------------------------------------------------
        # NORMALIZE
        # ----------------------------------------------------

        normalized = normalize_features(
            feature_df
        )

        # ----------------------------------------------------
        # SEQUENCES
        # ----------------------------------------------------

        X = create_sequences(
            normalized
        )

        compatibility_fallback = False

        if len(X) == 0:

            if (
                input_type == "single_measurement"
                and len(feature_df) == 1
            ):

                print(
                    "Using single-measurement "
                    "compatibility mode."
                )

                X = create_single_measurement_fallback(
                    normalized
                )

                compatibility_fallback = True

            else:

                raise ValueError(
                    f"Only {len(feature_df)} feature rows "
                    f"were created. "
                    f"{WINDOW_SIZE} real measurements "
                    f"are required."
                )

        LAST_X = X.copy()

        # ----------------------------------------------------
        # DEBUG
        # ----------------------------------------------------

        print("\nMODEL INPUT")
        print("Shape:", X.shape)
        print("Mean:", float(X.mean()))
        print("Std :", float(X.std()))
        print("Min :", float(X.min()))
        print("Max :", float(X.max()))

        print(
            "Fallback:",
            compatibility_fallback
        )

        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        raw_predictions = (
            model.predict(
                X,
                batch_size=64,
                verbose=0
            )
            .reshape(-1)
        )

        print("\nRAW OUTPUT")

        print(
            "Min:",
            float(raw_predictions.min())
        )

        print(
            "Max:",
            float(raw_predictions.max())
        )

        print(
            "Mean:",
            float(raw_predictions.mean())
        )

        # ----------------------------------------------------
        # RUL
        # ----------------------------------------------------

        predictions = inverse_log_rul(
            raw_predictions
        )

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

        # ----------------------------------------------------
        # TREND
        # ----------------------------------------------------

        if len(predictions) > 1:

            trend = float(
                predictions[-1]
                -
                predictions[0]
            )

        else:

            trend = 0.0

        # ----------------------------------------------------
        # RISK
        # ----------------------------------------------------

        risk = calculate_risk(
            final_rul
        )

        # ----------------------------------------------------
        # MAINTENANCE
        # ----------------------------------------------------

        recommendation = (
            maintenance_recommendation(
                final_rul
            )
        )

        # ----------------------------------------------------
        # UNCERTAINTY
        # ----------------------------------------------------

        uncertainty_data = {

            "available": False,

            "confidence_percentage": None,

            "prediction_std": None,

            "uncertainty_level": "Unavailable",

        }

        try:

            uncertainty_data = (
                calculate_uncertainty(
                    X
                )
            )

        except Exception as e:

            print(
                "Uncertainty calculation failed:",
                repr(e)
            )

        # ----------------------------------------------------
        # SENSOR DATA
        # ----------------------------------------------------

        sensor_data = build_sensor_chart(
            feature_df
        )

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        result = {

            "success": True,

            "filename": file.filename,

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

            "num_features":
                NUM_FEATURES,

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
                    float(value),
                    2
                )

                for value in predictions

            ],

            "sensor_data":
                sensor_data,

            "confidence":
                uncertainty_data.get(
                    "confidence_percentage"
                ),

            "uncertainty":
                uncertainty_data.get(
                    "prediction_std"
                ),

            "uncertainty_level":
                uncertainty_data.get(
                    "uncertainty_level"
                ),

            "shap_available":
                True,

            "uncertainty_available":
                uncertainty_data.get(
                    "available",
                    False
                ),

        }

        LAST_RESULT = result

        # ----------------------------------------------------
        # FINAL LOG
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("PREDICTION SUCCESSFUL")
        print("=" * 75)

        print(
            "Final RUL:",
            result["predicted_rul"]
        )

        print(
            "Risk:",
            result["risk"]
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
            "Sequences:",
            result["sequence_count"]
        )

        print("=" * 75)

        return result

    except ValueError as e:

        print(
            "PREDICTION ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        print(
            "SERVER ERROR:",
            repr(e)
        )

        raise HTTPException(
            status_code=500,
            detail=(
                f"Prediction failed: {str(e)}"
            )
        )