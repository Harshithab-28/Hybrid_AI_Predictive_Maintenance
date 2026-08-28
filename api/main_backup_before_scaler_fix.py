from pathlib import Path
import io
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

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
# MODEL CLASSES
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
# IMPORTANT: USE THE SAME SCALER USED DURING TRAINING
# ============================================================

SCALER_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "sequences"
    / "feature_scaler.pkl"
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

# Your V4 training output showed:
#
# log1p(RUL) / log1p(TRAIN_RUL_MAX)
#
# TRAIN_RUL_MAX was 2773 for the actual training split.

TRAIN_RUL_MAX = 2773.0
LOG_RUL_MAX = float(np.log1p(TRAIN_RUL_MAX))


# ============================================================
# RAW IEEE PHM MEASUREMENT
# ============================================================

# IEEE PHM 2012 raw acceleration files contain approximately:
#
# column 0 = metadata
# column 1 = metadata
# column 2 = metadata
# column 3 = time
# column 4 = X vibration
# column 5 = Y vibration
#
# Therefore X/Y are the LAST TWO numeric columns.

RAW_IEEE_MIN_COLUMNS = 6


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Predictive Maintenance API",
    version="5.0.0",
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
SCALER = None


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
def load_resources():

    global model
    global SCALER

    print("\n")
    print("=" * 70)
    print("STARTING IEEE PHM 2012 RUL API")
    print("=" * 70)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\nModel:")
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
    # SCALER
    # --------------------------------------------------------

    print("\nTraining scaler:")
    print(SCALER_PATH)

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"Training scaler not found:\n{SCALER_PATH}"
        )

    SCALER = joblib.load(SCALER_PATH)

    if not hasattr(SCALER, "mean_"):
        raise ValueError(
            "Loaded scaler is not a StandardScaler."
        )

    if len(SCALER.mean_) != NUM_FEATURES:
        raise ValueError(
            f"Scaler has {len(SCALER.mean_)} features. "
            f"Expected {NUM_FEATURES}."
        )

    print("Scaler loaded successfully.")

    print("Scaler feature count:", len(SCALER.mean_))

    print("\nTRAIN_RUL_MAX:", TRAIN_RUL_MAX)
    print("LOG_RUL_MAX:", LOG_RUL_MAX)

    print("\n")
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
        "model": "Hybrid Transformer-BiLSTM V4",
        "dataset": "IEEE PHM 2012",
        "window_size": WINDOW_SIZE,
        "features": NUM_FEATURES,
        "dynamic_prediction": True,
        "scaler": "data/processed/sequences/feature_scaler.pkl",
        "rul_transformation": (
            "expm1(normalized_log_rul * log1p(2773))"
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
        "scaler_loaded": SCALER is not None,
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
        "scaler": str(SCALER_PATH),
        "dynamic_csv_prediction": True,
        "raw_ieee_supported": True,
        "engineered_feature_csv_supported": True,
        "multi_measurement_csv_supported": True,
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
# DETECT ENGINEERED FEATURE CSV
# ============================================================

def is_engineered_feature_csv(df):

    columns = {
        str(c).strip().lower()
        for c in df.columns
    }

    return all(
        feature in columns
        for feature in FEATURE_COLUMNS
    )


# ============================================================
# ENGINEERED CSV
# ============================================================

def engineered_csv_to_features(df):

    column_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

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

    return output.reset_index(drop=True)


# ============================================================
# RAW IEEE FILE → ONE FEATURE ROW
# ============================================================

def raw_ieee_measurement_to_features(
    df,
    measurement_name="measurement"
):

    # --------------------------------------------------------
    # Convert all columns to numeric where possible
    # --------------------------------------------------------

    numeric = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric = numeric.dropna(
        axis=1,
        how="all"
    )

    if numeric.shape[1] < RAW_IEEE_MIN_COLUMNS:

        raise ValueError(
            "Raw IEEE CSV does not contain enough "
            "numeric columns."
        )

    # --------------------------------------------------------
    # IEEE PHM format:
    #
    # last two numeric columns = X and Y
    # --------------------------------------------------------

    x_column = numeric.columns[-2]
    y_column = numeric.columns[-1]

    x_values = numeric[x_column].dropna().to_numpy(
        dtype=np.float64
    )

    y_values = numeric[y_column].dropna().to_numpy(
        dtype=np.float64
    )

    length = min(
        len(x_values),
        len(y_values)
    )

    if length < 2:

        raise ValueError(
            f"{measurement_name}: not enough X/Y data."
        )

    x_values = x_values[:length]
    y_values = y_values[:length]

    x_features = calculate_features(
        x_values
    )

    y_features = calculate_features(
        y_values
    )

    result = x_features + y_features

    return pd.DataFrame(
        [result],
        columns=FEATURE_COLUMNS
    )


# ============================================================
# RAW MULTI-MEASUREMENT CSV
# ============================================================

def raw_multi_measurement_csv_to_features(df):

    # --------------------------------------------------------
    # This supports a CSV containing multiple measurements
    # separated by a "measurement" column.
    #
    # Example:
    #
    # measurement,x,y
    # 1,...,...
    # 1,...,...
    # ...
    # 2,...,...
    # ...
    # --------------------------------------------------------

    column_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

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

    # --------------------------------------------------------
    # Find X/Y columns
    # --------------------------------------------------------

    lower_map = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    x_column = None
    y_column = None

    for name in [
        "x",
        "x_axis",
        "xaxis",
        "vibration_x",
        "horizontal",
    ]:

        if name in lower_map:

            x_column = lower_map[name]
            break

    for name in [
        "y",
        "y_axis",
        "yaxis",
        "vibration_y",
        "vertical",
    ]:

        if name in lower_map:

            y_column = lower_map[name]
            break

    if x_column is None or y_column is None:

        numeric_columns = (
            df.select_dtypes(
                include=np.number
            ).columns.tolist()
        )

        ignored = {
            measurement_column,
            "rul",
            "time",
            "timestamp",
            "cycle",
        }

        usable = [
            c
            for c in numeric_columns
            if c not in ignored
        ]

        if len(usable) < 2:
            return None

        x_column = usable[-2]
        y_column = usable[-1]

    rows = []

    for measurement_id, group in df.groupby(
        measurement_column,
        sort=True
    ):

        x = pd.to_numeric(
            group[x_column],
            errors="coerce"
        ).dropna().to_numpy(
            dtype=np.float64
        )

        y = pd.to_numeric(
            group[y_column],
            errors="coerce"
        ).dropna().to_numpy(
            dtype=np.float64
        )

        length = min(
            len(x),
            len(y)
        )

        if length < 2:
            continue

        x = x[:length]
        y = y[:length]

        rows.append(
            calculate_features(x)
            +
            calculate_features(y)
        )

    if len(rows) == 0:
        return None

    return pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS
    )


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(contents):

    # --------------------------------------------------------
    # FIRST: normal header CSV
    # --------------------------------------------------------

    try:

        df = pd.read_csv(
            io.BytesIO(contents)
        )

        if not df.empty:

            # Engineered CSV
            if is_engineered_feature_csv(df):

                print(
                    "Detected engineered feature CSV."
                )

                return engineered_csv_to_features(
                    df
                )

            # Multi-measurement CSV
            multi_features = (
                raw_multi_measurement_csv_to_features(
                    df
                )
            )

            if multi_features is not None:

                print(
                    "Detected multi-measurement CSV."
                )

                return multi_features

    except Exception as e:

        print(
            "Normal CSV parse attempt:",
            repr(e)
        )

    # --------------------------------------------------------
    # SECOND: IEEE RAW HEADERLESS CSV
    # --------------------------------------------------------

    raw_df = pd.read_csv(
        io.BytesIO(contents),
        header=None
    )

    if raw_df.empty:

        raise ValueError(
            "Uploaded CSV is empty."
        )

    print(
        "Detected raw IEEE PHM CSV."
    )

    print(
        "Raw shape:",
        raw_df.shape
    )

    feature_df = (
        raw_ieee_measurement_to_features(
            raw_df
        )
    )

    return feature_df


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_features(feature_df):

    global SCALER

    if SCALER is None:

        raise RuntimeError(
            "Training scaler is not loaded."
        )

    data = feature_df[
        FEATURE_COLUMNS
    ].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Median filling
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

    normalized = SCALER.transform(
        values
    )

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
# CREATE SEQUENCES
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
            f"The V4 model requires {WINDOW_SIZE} "
            f"consecutive measurement feature rows."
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

    for i in range(
        number_of_sequences
    ):

        X[i] = normalized_features[
            i:i + WINDOW_SIZE
        ]

    return X


# ============================================================
# INVERSE LOG RUL
# ============================================================

def inverse_log_rul(
    raw_predictions
):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64
    )

    # The network target is:
    #
    # log1p(RUL) / log1p(2773)
    #
    # Therefore:
    #
    # RUL = expm1(
    #     prediction * log1p(2773)
    # )

    predictions = np.expm1(
        raw_predictions
        * LOG_RUL_MAX
    )

    predictions = np.maximum(
        predictions,
        0.0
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
# PREDICT
# ============================================================

@app.post("/predict")
async def predict_rul(
    file: UploadFile = File(...)
):

    if model is None:

        raise HTTPException(
            status_code=500,
            detail="Model is not loaded."
        )

    if SCALER is None:

        raise HTTPException(
            status_code=500,
            detail="Training scaler is not loaded."
        )

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    if not file.filename.lower().endswith(
        ".csv"
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:

        # ----------------------------------------------------
        # READ
        # ----------------------------------------------------

        contents = await file.read()

        if not contents:

            raise ValueError(
                "Uploaded file is empty."
            )

        print("\n")
        print("=" * 70)
        print("DYNAMIC RUL PREDICTION")
        print("=" * 70)

        print(
            "Filename:",
            file.filename
        )

        # ----------------------------------------------------
        # CSV → 20 FEATURES
        # ----------------------------------------------------

        feature_df = read_uploaded_csv(
            contents
        )

        print(
            "Generated feature rows:",
            len(feature_df)
        )

        print(
            "Feature shape:",
            feature_df.shape
        )

        # ----------------------------------------------------
        # SHOW ACTUAL FEATURES
        # ----------------------------------------------------

        print("\nFeature sample:")

        print(
            feature_df[
                FEATURE_COLUMNS
            ].head(3).to_string(
                index=False
            )
        )

        # ----------------------------------------------------
        # NORMALIZE USING TRAINING SCALER
        # ----------------------------------------------------

        normalized = normalize_features(
            feature_df
        )

        print(
            "\nNormalized shape:",
            normalized.shape
        )

        # ----------------------------------------------------
        # SEQUENCES
        # ----------------------------------------------------

        X = create_sequences(
            normalized
        )

        print(
            "Model input shape:",
            X.shape
        )

        # ----------------------------------------------------
        # IMPORTANT DEBUG
        # ----------------------------------------------------

        print(
            "\nInput statistics:"
        )

        print(
            "X min :",
            float(X.min())
        )

        print(
            "X max :",
            float(X.max())
        )

        print(
            "X mean:",
            float(X.mean())
        )

        print(
            "X std :",
            float(X.std())
        )

        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        raw_predictions = model.predict(
            X,
            batch_size=64,
            verbose=0
        ).reshape(-1)

        print(
            "\nRaw model output:"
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

        # ----------------------------------------------------
        # REAL RUL
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # CURRENT CONDITION
        # ----------------------------------------------------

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
        # RECOMMENDATION
        # ----------------------------------------------------

        recommendation = (
            maintenance_recommendation(
                final_rul
            )
        )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        result = {

            "success": True,

            "filename":
                file.filename,

            "model":
                "Hybrid Transformer-BiLSTM V4",

            "dataset":
                "IEEE PHM 2012",

            "input_rows":
                int(
                    len(
                        pd.read_csv(
                            io.BytesIO(contents)
                        )
                    )
                ),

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

            "rul_transformation":
                "expm1(raw_output * log1p(2773))",

            "predictions": [
                round(
                    float(v),
                    2
                )
                for v in predictions
            ],
        }

        print("\n")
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

        print("=" * 70)

        return result

    except ValueError as e:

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