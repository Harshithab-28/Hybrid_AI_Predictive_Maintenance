import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.hybrid_transformer_bilstm import (
    build_hybrid_model
)


# ============================================================
# CONFIGURATION
# ============================================================

# IEEE PHM 2012 processed sequence directory
SEQUENCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "sequences"
    / "ieee_clean"
)

# Model output directory
MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

# Training output directory
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "training"
)

# Saved model
MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm.keras"
)

# Training history
HISTORY_PATH = (
    OUTPUT_DIR
    / "training_history.csv"
)

# Validation predictions
PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "validation_predictions.csv"
)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

SEQUENCE_LENGTH = 30

# IMPORTANT:
# IEEE PHM 2012 data contains 20 processed features
NUM_FEATURES = 20

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
LSTM_UNITS = 64

DROPOUT = 0.2

EPOCHS = 50
BATCH_SIZE = 64

LEARNING_RATE = 0.001

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading IEEE PHM 2012 sequences...")

    X_train = np.load(
        SEQUENCE_DIR / "X_train.npy"
    )

    y_train = np.load(
        SEQUENCE_DIR / "y_train.npy"
    )

    X_validation = np.load(
        SEQUENCE_DIR / "X_validation.npy"
    )

    y_validation = np.load(
        SEQUENCE_DIR / "y_validation.npy"
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# CHECK DATA
# ============================================================

def check_data(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    print("\n" + "=" * 70)
    print("DATA VALIDATION")
    print("=" * 70)

    print(
        f"X_train shape       : {X_train.shape}"
    )

    print(
        f"y_train shape       : {y_train.shape}"
    )

    print(
        f"X_validation shape  : {X_validation.shape}"
    )

    print(
        f"y_validation shape  : {y_validation.shape}"
    )

    print(
        f"X dtype             : {X_train.dtype}"
    )

    print(
        f"y dtype             : {y_train.dtype}"
    )

    print(
        f"X minimum           : {X_train.min():.6f}"
    )

    print(
        f"X maximum           : {X_train.max():.6f}"
    )

    print(
        f"y minimum           : {y_train.min():.6f}"
    )

    print(
        f"y maximum           : {y_train.max():.6f}"
    )

    print(
        f"NaN in X_train      : {np.isnan(X_train).any()}"
    )

    print(
        f"NaN in y_train      : {np.isnan(y_train).any()}"
    )

    print(
        f"NaN in X_validation : {np.isnan(X_validation).any()}"
    )

    print(
        f"NaN in y_validation : {np.isnan(y_validation).any()}"
    )

    # --------------------------------------------------------
    # Shape checks
    # --------------------------------------------------------

    if X_train.ndim != 3:
        raise ValueError(
            f"X_train must be 3-dimensional. "
            f"Found: {X_train.ndim}"
        )

    if X_train.shape[1] != SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected sequence length "
            f"{SEQUENCE_LENGTH}, but found "
            f"{X_train.shape[1]}"
        )

    if X_train.shape[2] != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} features, "
            f"but found {X_train.shape[2]}"
        )

    if X_validation.shape[2] != NUM_FEATURES:
        raise ValueError(
            f"Validation data contains "
            f"{X_validation.shape[2]} features, "
            f"but expected {NUM_FEATURES}"
        )

    if np.isnan(X_train).any():
        raise ValueError(
            "X_train contains NaN values."
        )

    if np.isnan(y_train).any():
        raise ValueError(
            "y_train contains NaN values."
        )

    if np.isnan(X_validation).any():
        raise ValueError(
            "X_validation contains NaN values."
        )

    if np.isnan(y_validation).any():
        raise ValueError(
            "y_validation contains NaN values."
        )

    print("\nData validation successful!")


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    print("\n" + "=" * 70)
    print("BUILDING HYBRID TRANSFORMER-BiLSTM MODEL")
    print("=" * 70)

    model = build_hybrid_model(

        sequence_length=SEQUENCE_LENGTH,

        num_features=NUM_FEATURES,

        d_model=D_MODEL,

        num_heads=NUM_HEADS,

        ff_dim=FF_DIM,

        lstm_units=LSTM_UNITS,

        dropout=DROPOUT
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # RUL is a regression problem.
    #
    # Therefore:
    # loss = Mean Squared Error
    # metric = Mean Absolute Error
    # --------------------------------------------------------

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(

        optimizer=optimizer,

        loss="mse",

        metrics=[
            tf.keras.metrics.MeanAbsoluteError(
                name="mae"
            )
        ]
    )

    print("\nModel created successfully.")

    print("\nModel summary:\n")

    model.summary()

    return model


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    print("\n" + "=" * 70)
    print("STARTING MODEL TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=8,

        restore_best_weights=True,

        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=4,

        min_lr=1e-6,

        verbose=1
    )

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=str(MODEL_PATH),

        monitor="val_loss",

        save_best_only=True,

        verbose=1
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    history = model.fit(

        X_train,

        y_train,

        validation_data=(

            X_validation,

            y_validation
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        shuffle=True,

        callbacks=[

            early_stopping,

            reduce_lr,

            model_checkpoint
        ],

        verbose=1
    )

    print("\nTraining completed.")

    return history


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_training_history(history):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    print(
        f"\nTraining history saved to:\n"
        f"{HISTORY_PATH}"
    )


# ============================================================
# VALIDATION EVALUATION
# ============================================================

def evaluate_validation(
    model,
    X_validation,
    y_validation
):

    print("\n" + "=" * 70)
    print("VALIDATION EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    predictions = model.predict(

        X_validation,

        batch_size=BATCH_SIZE,

        verbose=1
    )

    # Convert shape:
    # (486, 1)
    #
    # to:
    # (486,)

    predictions = predictions.reshape(-1)

    # --------------------------------------------------------
    # Prevent impossible negative RUL predictions
    # --------------------------------------------------------

    predictions = np.maximum(
        predictions,
        0
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            predictions
        )
    )

    r2 = r2_score(
        y_validation,
        predictions
    )

    print("\nValidation Results")
    print("-" * 40)

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "actual_rul": y_validation,

        "predicted_rul": predictions

    })

    prediction_df.to_csv(

        PREDICTIONS_PATH,

        index=False
    )

    print(
        f"\nValidation predictions saved to:\n"
        f"{PREDICTIONS_PATH}"
    )

    return {

        "mae": mae,

        "rmse": rmse,

        "r2": r2
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")

    print("=" * 70)

    print(
        "HYBRID TRANSFORMER-BiLSTM "
        "PREDICTIVE MAINTENANCE"
    )

    print(
        "IEEE PHM 2012 DATASET"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Check sequence directory
    # --------------------------------------------------------

    if not SEQUENCE_DIR.exists():

        raise FileNotFoundError(

            f"\nSequence directory not found:\n"
            f"{SEQUENCE_DIR}\n\n"

            "Make sure the IEEE PHM 2012 "
            "preprocessing has been completed."
        )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation

    ) = load_data()

    # --------------------------------------------------------
    # Validate data
    # --------------------------------------------------------

    check_data(

        X_train,

        y_train,

        X_validation,

        y_validation
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    history = train_model(

        model,

        X_train,

        y_train,

        X_validation,

        y_validation
    )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    save_training_history(
        history
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = evaluate_validation(

        model,

        X_validation,

        y_validation
    )

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "FINAL TRAINING RESULTS"
    )

    print("=" * 70)

    print(
        f"MAE  : {results['mae']:.4f}"
    )

    print(
        f"RMSE : {results['rmse']:.4f}"
    )

    print(
        f"R²   : {results['r2']:.4f}"
    )

    print("\nModel saved at:")

    print(
        MODEL_PATH
    )

    print("\n" + "=" * 70)

    print(
        "TRAINING PIPELINE COMPLETED SUCCESSFULLY"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()