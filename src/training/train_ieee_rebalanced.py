from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent

sys.path.insert(0, str(SRC_DIR))

from models.hybrid_transformer_bilstm import build_hybrid_model


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_balanced"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
)

MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm_ieee_rebalanced.keras"
)

PREDICTION_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee"
)

PREDICTION_PATH = (
    PREDICTION_DIR
    / "rebalanced_predictions.csv"
)

WINDOW_SIZE = 30
NUM_FEATURES = 20

BATCH_SIZE = 32
EPOCHS = 50

LEARNING_RATE = 0.0005

VALIDATION_SPLIT = 0.20
RANDOM_SEED = 42


# ============================================================
# LOAD BALANCED DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("IEEE PHM 2012 REBALANCED MODEL TRAINING")
    print("=" * 70)

    X = np.load(
        SEQUENCE_DIR / "X_train.npy"
    )

    y = np.load(
        SEQUENCE_DIR / "y_train.npy"
    )

    print("\nLoaded balanced dataset:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    if X.ndim != 3:
        raise ValueError(
            f"Expected X to have 3 dimensions, got {X.ndim}"
        )

    if X.shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"Expected window size {WINDOW_SIZE}, "
            f"got {X.shape[1]}"
        )

    if X.shape[2] != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} features, "
            f"got {X.shape[2]}"
        )

    if len(X) != len(y):
        raise ValueError(
            "X and y have different numbers of samples."
        )

    # --------------------------------------------------------
    # Shuffle
    # --------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    indices = np.arange(len(X))
    rng.shuffle(indices)

    X = X[indices]
    y = y[indices]

    # --------------------------------------------------------
    # Train / validation split
    # --------------------------------------------------------

    validation_size = int(
        len(X) * VALIDATION_SPLIT
    )

    if validation_size <= 0:
        raise ValueError(
            "Validation set is empty."
        )

    X_validation = X[:validation_size]
    y_validation = y[:validation_size]

    X_train = X[validation_size:]
    y_train = y[validation_size:]

    print("\nDataset split:")
    print(
        "X_train      :",
        X_train.shape
    )

    print(
        "y_train      :",
        y_train.shape
    )

    print(
        "X_validation :",
        X_validation.shape
    )

    print(
        "y_validation :",
        y_validation.shape
    )

    # --------------------------------------------------------
    # Test data
    # --------------------------------------------------------
    # No separate IEEE test sequence files currently exist.
    # We keep a separate holdout portion from the balanced
    # dataset for final evaluation.

    test_size = int(
        len(X_train) * 0.20
    )

    X_test = X_train[:test_size]
    y_test = y_train[:test_size]

    X_train = X_train[test_size:]
    y_train = y_train[test_size:]

    print(
        "X_test       :",
        X_test.shape
    )

    print(
        "y_test       :",
        y_test.shape
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    )


# ============================================================
# RUL DISTRIBUTION
# ============================================================

def print_distribution(y, title):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        "RUL 0-20    :",
        np.sum(y <= 20)
    )

    print(
        "RUL 21-50   :",
        np.sum(
            (y > 20) &
            (y <= 50)
        )
    )

    print(
        "RUL 51-100  :",
        np.sum(
            (y > 50) &
            (y <= 100)
        )
    )

    print(
        "RUL 101-124 :",
        np.sum(
            (y > 100) &
            (y < 125)
        )
    )

    print(
        "RUL 125     :",
        np.sum(y == 125)
    )

    print(
        "Minimum     :",
        y.min()
    )

    print(
        "Maximum     :",
        y.max()
    )

    print(
        "Mean        :",
        y.mean()
    )

    print(
        "Std         :",
        y.std()
    )


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    print("\n" + "=" * 70)
    print("BUILDING HYBRID TRANSFORMER-BiLSTM MODEL")
    print("=" * 70)

    model = build_hybrid_model(
        sequence_length=WINDOW_SIZE,
        num_features=NUM_FEATURES,
        d_model=64,
        num_heads=4,
        ff_dim=128,
        lstm_units=64,
        dropout=0.2
    )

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
    print("REBALANCED MODEL TRAINING")
    print("=" * 70)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    print("\n===== DATA CHECK =====")

    print(
        "X_train      :",
        X_train.shape
    )

    print(
        "y_train      :",
        y_train.shape
    )

    print(
        "X_validation :",
        X_validation.shape
    )

    print(
        "y_validation :",
        y_validation.shape
    )

    print("\n===== TRAINING CONFIGURATION =====")

    print(
        "Learning rate:",
        LEARNING_RATE
    )

    print(
        "Batch size   :",
        BATCH_SIZE
    )

    print(
        "Max epochs   :",
        EPOCHS
    )

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Validation samples:",
        len(X_validation)
    )

    print("\nStarting training...")

    history = model.fit(
        X_train,
        y_train,

        validation_data=(
            X_validation,
            y_validation
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=[
            early_stopping,
            reduce_lr,
            checkpoint
        ],

        verbose=1
    )

    return history


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    mse = np.mean(
        (y_true - y_pred) ** 2
    )

    rmse = np.sqrt(mse)

    mae = np.mean(
        np.abs(
            y_true - y_pred
        )
    )

    ss_res = np.sum(
        (y_true - y_pred) ** 2
    )

    ss_tot = np.sum(
        (
            y_true -
            np.mean(y_true)
        ) ** 2
    )

    if ss_tot == 0:
        r2 = 0.0
    else:
        r2 = 1 - (
            ss_res / ss_tot
        )

    return (
        mse,
        rmse,
        mae,
        r2
    )


# ============================================================
# RUL RANGE PERFORMANCE
# ============================================================

def evaluate_rul_ranges(
    y_true,
    y_pred
):

    print("\n" + "=" * 70)
    print("RUL RANGE PERFORMANCE")
    print("=" * 70)

    ranges = [
        (
            "0-20",
            y_true <= 20
        ),
        (
            "21-50",
            (y_true > 20) &
            (y_true <= 50)
        ),
        (
            "51-100",
            (y_true > 50) &
            (y_true <= 100)
        ),
        (
            "101-124",
            (y_true > 100) &
            (y_true < 125)
        ),
        (
            "125",
            y_true == 125
        )
    ]

    print(
        f"\n{'Range':<12}"
        f"{'Samples':<10}"
        f"{'MAE':<15}"
        f"{'Actual Mean':<15}"
        f"{'Pred Mean':<15}"
    )

    print("-" * 67)

    for range_name, mask in ranges:

        count = np.sum(mask)

        if count == 0:
            continue

        actual = y_true[mask]
        predicted = y_pred[mask]

        range_mae = np.mean(
            np.abs(
                actual - predicted
            )
        )

        actual_mean = np.mean(actual)

        predicted_mean = np.mean(predicted)

        print(
            f"{range_name:<12}"
            f"{count:<10}"
            f"{range_mae:<15.4f}"
            f"{actual_mean:<15.4f}"
            f"{predicted_mean:<15.4f}"
        )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_test,
    predictions
):

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df = pd.DataFrame({

        "actual_rul":
            y_test,

        "predicted_rul":
            predictions,

        "error":
            predictions - y_test,

        "absolute_error":
            np.abs(
                predictions - y_test
            )
    })

    prediction_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    print(
        "\nPredictions saved to:"
    )

    print(
        PREDICTION_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    ) = load_data()

    # --------------------------------------------------------
    # Print distributions
    # --------------------------------------------------------

    print_distribution(
        y_train,
        "TRAINING RUL DISTRIBUTION"
    )

    print_distribution(
        y_validation,
        "VALIDATION RUL DISTRIBUTION"
    )

    print_distribution(
        y_test,
        "TEST RUL DISTRIBUTION"
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model()

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # Load best model
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("LOADING BEST MODEL")
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Best model not found:\n{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Best model loaded:"
    )

    print(
        MODEL_PATH
    )

    # --------------------------------------------------------
    # Test evaluation
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)

    test_loss, test_mae = model.evaluate(
        X_test,
        y_test,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    print(
        "\nKeras Test Loss:",
        test_loss
    )

    print(
        "Keras Test MAE :",
        test_mae
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print(
        "\nGenerating predictions..."
    )

    predictions = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=1
    ).flatten()

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    (
        mse,
        rmse,
        mae,
        r2
    ) = calculate_metrics(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # Prediction statistics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PREDICTION STATISTICS")
    print("=" * 70)

    print(
        "Actual RUL min:",
        y_test.min()
    )

    print(
        "Actual RUL max:",
        y_test.max()
    )

    print(
        "Actual RUL mean:",
        y_test.mean()
    )

    print(
        "Predicted RUL min:",
        predictions.min()
    )

    print(
        "Predicted RUL max:",
        predictions.max()
    )

    print(
        "Predicted RUL mean:",
        predictions.mean()
    )

    print(
        "Predicted RUL std:",
        predictions.std()
    )

    # --------------------------------------------------------
    # Final metrics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL TEST METRICS")
    print("=" * 70)

    print(
        f"\nTest MSE  : {mse:.4f}"
    )

    print(
        f"Test RMSE : {rmse:.4f}"
    )

    print(
        f"Test MAE  : {mae:.4f}"
    )

    print(
        f"Test R²   : {r2:.4f}"
    )

    # --------------------------------------------------------
    # RUL ranges
    # --------------------------------------------------------

    evaluate_rul_ranges(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # First 20 predictions
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FIRST 20 PREDICTIONS")
    print("=" * 70)

    print(
        "\nNo.    Actual RUL    "
        "Predicted RUL    Error"
    )

    for i, (
        actual,
        predicted
    ) in enumerate(
        zip(
            y_test[:20],
            predictions[:20]
        ),
        start=1
    ):

        error = predicted - actual

        print(
            f"{i:<7}"
            f"{actual:<14.2f}"
            f"{predicted:<17.2f}"
            f"{error:.2f}"
        )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    save_predictions(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print(
        "\nModel saved to:"
    )

    print(
        MODEL_PATH
    )

    print(
        "\nPredictions saved to:"
    )

    print(
        PREDICTION_PATH
    )

    print(
        "\nFINAL METRICS:"
    )

    print(
        f"RMSE: {rmse:.4f}"
    )

    print(
        f"MAE : {mae:.4f}"
    )

    print(
        f"R²  : {r2:.4f}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()