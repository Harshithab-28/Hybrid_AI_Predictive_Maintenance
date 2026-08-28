from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf


# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = (
    Path(__file__)
    .resolve()
    .parents[1]
)

PROJECT_DIR = (
    SRC_DIR.parent
)

sys.path.insert(
    0,
    str(SRC_DIR)
)

from models.hybrid_transformer_bilstm import (
    build_hybrid_model
)


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# TRAINING DATA
# ------------------------------------------------------------

TRAIN_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_balanced"
)

# ------------------------------------------------------------
# ORIGINAL VALIDATION / TEST TARGETS
# ------------------------------------------------------------

ORIGINAL_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee"
)

# ------------------------------------------------------------
# MODEL DIRECTORY
# ------------------------------------------------------------

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
)

MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm_ieee_rebalanced.keras"
)

# ------------------------------------------------------------
# PREDICTION DIRECTORY
# ------------------------------------------------------------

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

HISTORY_PATH = (
    PREDICTION_DIR
    / "rebalanced_training_history.csv"
)

# ============================================================
# MODEL PARAMETERS
# ============================================================

WINDOW_SIZE = 30
NUM_FEATURES = 20

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.0001

RUL_MIN = 0.0
RUL_MAX = 125.0

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(
    RANDOM_SEED
)

tf.random.set_seed(
    RANDOM_SEED
)


# ============================================================
# WEIGHTED HUBER LOSS
# ============================================================

@tf.keras.utils.register_keras_serializable()
def weighted_huber_loss(
    y_true,
    y_pred
):

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    error = (
        y_true -
        y_pred
    )

    abs_error = tf.abs(
        error
    )

    delta = 10.0

    # --------------------------------------------------------
    # Huber loss
    # --------------------------------------------------------

    huber = tf.where(
        abs_error <= delta,

        0.5 *
        tf.square(error),

        delta *
        (
            abs_error -
            0.5 * delta
        )
    )

    # --------------------------------------------------------
    # RUL weights
    #
    # More importance to low RUL.
    # --------------------------------------------------------

    weights = tf.where(
        y_true <= 20.0,

        4.0,

        tf.where(
            y_true <= 50.0,

            3.0,

            tf.where(
                y_true <= 100.0,

                1.5,

                1.0
            )
        )
    )

    weighted_loss = (
        weights *
        huber
    )

    return tf.reduce_mean(
        weighted_loss
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)

    print(
        "IEEE PHM 2012 "
        "REBALANCED HYBRID TRANSFORMER-BiLSTM"
    )

    print("=" * 70)

    # ========================================================
    # TRAINING
    # ========================================================

    print(
        "\nLoading normalized "
        "balanced training data..."
    )

    X_train_path = (
        TRAIN_DIR
        / "X_train_normalized.npy"
    )

    y_train_path = (
        TRAIN_DIR
        / "y_train.npy"
    )

    if not X_train_path.exists():

        raise FileNotFoundError(
            f"\nTraining input not found:\n"
            f"{X_train_path}"
        )

    if not y_train_path.exists():

        raise FileNotFoundError(
            f"\nTraining target not found:\n"
            f"{y_train_path}"
        )

    X_train = np.load(
        X_train_path
    ).astype(
        np.float32
    )

    y_train = np.load(
        y_train_path
    ).astype(
        np.float32
    )

    print(
        "X_train:",
        X_train.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print(
        "\nLoading normalized validation data..."
    )

    X_validation_path = (
        TRAIN_DIR
        / "X_validation_normalized.npy"
    )

    y_validation_path = (
        ORIGINAL_DIR
        / "y_validation.npy"
    )

    if not X_validation_path.exists():

        raise FileNotFoundError(
            f"\nValidation input not found:\n"
            f"{X_validation_path}"
        )

    if not y_validation_path.exists():

        raise FileNotFoundError(
            f"\nValidation target not found:\n"
            f"{y_validation_path}"
        )

    X_validation = np.load(
        X_validation_path
    ).astype(
        np.float32
    )

    y_validation = np.load(
        y_validation_path
    ).astype(
        np.float32
    )

    print(
        "X_validation:",
        X_validation.shape
    )

    print(
        "y_validation:",
        y_validation.shape
    )

    # ========================================================
    # TEST
    # ========================================================

    print(
        "\nLoading normalized test data..."
    )

    X_test_path = (
        TRAIN_DIR
        / "X_test_normalized.npy"
    )

    y_test_path = (
        ORIGINAL_DIR
        / "y_test.npy"
    )

    if not X_test_path.exists():

        raise FileNotFoundError(
            f"\nTest input not found:\n"
            f"{X_test_path}"
        )

    if not y_test_path.exists():

        raise FileNotFoundError(
            f"\nTest target not found:\n"
            f"{y_test_path}"
        )

    X_test = np.load(
        X_test_path
    ).astype(
        np.float32
    )

    y_test = np.load(
        y_test_path
    ).astype(
        np.float32
    )

    print(
        "X_test:",
        X_test.shape
    )

    print(
        "y_test:",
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
# DATA VALIDATION
# ============================================================

def validate_data(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test
):

    print(
        "\n" + "=" * 70
    )

    print(
        "DATA VALIDATION"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    assert X_train.ndim == 3
    assert X_validation.ndim == 3
    assert X_test.ndim == 3

    assert (
        X_train.shape[1]
        == WINDOW_SIZE
    )

    assert (
        X_train.shape[2]
        == NUM_FEATURES
    )

    assert (
        X_validation.shape[1]
        == WINDOW_SIZE
    )

    assert (
        X_validation.shape[2]
        == NUM_FEATURES
    )

    assert (
        X_test.shape[1]
        == WINDOW_SIZE
    )

    assert (
        X_test.shape[2]
        == NUM_FEATURES
    )

    # --------------------------------------------------------
    # Sample counts
    # --------------------------------------------------------

    assert (
        len(X_train)
        == len(y_train)
    )

    assert (
        len(X_validation)
        == len(y_validation)
    )

    assert (
        len(X_test)
        == len(y_test)
    )

    # --------------------------------------------------------
    # Finite checks
    # --------------------------------------------------------

    datasets = [
        ("X_train", X_train),
        ("X_validation", X_validation),
        ("X_test", X_test),
        ("y_train", y_train),
        ("y_validation", y_validation),
        ("y_test", y_test)
    ]

    for name, data in datasets:

        if not np.isfinite(data).all():

            raise ValueError(
                f"{name} contains "
                f"NaN or infinite values."
            )

    # --------------------------------------------------------
    # RUL limits
    # --------------------------------------------------------

    for name, y in [

        ("TRAIN", y_train),

        ("VALIDATION", y_validation),

        ("TEST", y_test)

    ]:

        if np.any(
            y < RUL_MIN
        ):

            raise ValueError(
                f"{name} contains RUL < 0"
            )

        if np.any(
            y > RUL_MAX
        ):

            raise ValueError(
                f"{name} contains RUL > 125"
            )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print(
        "\n✓ Window size:",
        WINDOW_SIZE
    )

    print(
        "✓ Number of features:",
        NUM_FEATURES
    )

    print(
        "✓ Training:",
        X_train.shape
    )

    print(
        "✓ Validation:",
        X_validation.shape
    )

    print(
        "✓ Test:",
        X_test.shape
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print(
        "\nTraining feature statistics:"
    )

    print(
        "Minimum:",
        X_train.min()
    )

    print(
        "Maximum:",
        X_train.max()
    )

    print(
        "Mean:",
        X_train.mean()
    )

    print(
        "Std:",
        X_train.std()
    )

    print(
        "\nValidation feature statistics:"
    )

    print(
        "Minimum:",
        X_validation.min()
    )

    print(
        "Maximum:",
        X_validation.max()
    )

    print(
        "Mean:",
        X_validation.mean()
    )

    print(
        "Std:",
        X_validation.std()
    )

    print(
        "\nTest feature statistics:"
    )

    print(
        "Minimum:",
        X_test.min()
    )

    print(
        "Maximum:",
        X_test.max()
    )

    print(
        "Mean:",
        X_test.mean()
    )

    print(
        "Std:",
        X_test.std()
    )

    print(
        "\n✓ Data validation completed."
    )


# ============================================================
# RUL DISTRIBUTION
# ============================================================

def print_distribution(
    y,
    title
):

    print(
        "\n" + "=" * 70
    )

    print(title)

    print(
        "=" * 70
    )

    ranges = [

        (
            "0-20",
            (y >= 0) &
            (y <= 20)
        ),

        (
            "21-50",
            (y > 20) &
            (y <= 50)
        ),

        (
            "51-100",
            (y > 50) &
            (y <= 100)
        ),

        (
            "101-124",
            (y > 100) &
            (y < 125)
        ),

        (
            "125",
            y == 125
        )
    ]

    for name, mask in ranges:

        print(
            f"{name:<12}: "
            f"{np.sum(mask)}"
        )

    print(
        f"{'Total':<12}: "
        f"{len(y)}"
    )

    print(
        "\nMean:",
        f"{y.mean():.4f}"
    )

    print(
        "Std :",
        f"{y.std():.4f}"
    )


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "BUILDING HYBRID "
        "TRANSFORMER-BiLSTM MODEL"
    )

    print(
        "=" * 70
    )

    model = build_hybrid_model(

        sequence_length=WINDOW_SIZE,

        num_features=NUM_FEATURES,

        d_model=64,

        num_heads=4,

        ff_dim=128,

        lstm_units=64,

        dropout=0.2
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = (
        tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0
        )
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(

        optimizer=optimizer,

        loss=weighted_huber_loss,

        metrics=[

            tf.keras.metrics.MeanAbsoluteError(
                name="mae"
            ),

            tf.keras.metrics.RootMeanSquaredError(
                name="rmse"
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

    print(
        "\n" + "=" * 70
    )

    print(
        "REBALANCED HYBRID MODEL TRAINING"
    )

    print(
        "=" * 70
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # EARLY STOPPING
    # ========================================================

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=15,

            min_delta=0.01,

            restore_best_weights=True,

            verbose=1
        )
    )

    # ========================================================
    # LEARNING RATE REDUCTION
    # ========================================================

    reduce_lr = (
        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.5,

            patience=6,

            min_lr=1e-7,

            verbose=1
        )
    )

    # ========================================================
    # CHECKPOINT
    # ========================================================

    checkpoint = (
        tf.keras.callbacks.ModelCheckpoint(

            filepath=str(
                MODEL_PATH
            ),

            monitor="val_loss",

            save_best_only=True,

            save_weights_only=False,

            verbose=1
        )
    )

    # ========================================================
    # CONFIGURATION
    # ========================================================

    print(
        "\n===== TRAINING CONFIGURATION ====="
    )

    print(
        "Loss         : Weighted Huber"
    )

    print(
        "Huber delta  : 10.0"
    )

    print(
        "Low RUL weight:"
    )

    print(
        "  0-20       : 4.0"
    )

    print(
        "  21-50      : 3.0"
    )

    print(
        "  51-100     : 1.5"
    )

    print(
        "  101-125    : 1.0"
    )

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

    print(
        "\nStarting training..."
    )

    # ========================================================
    # TRAIN
    # ========================================================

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

    y_true = np.asarray(
        y_true,
        dtype=np.float64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64
    )

    error = (
        y_true -
        y_pred
    )

    mse = np.mean(
        error ** 2
    )

    rmse = np.sqrt(
        mse
    )

    mae = np.mean(
        np.abs(error)
    )

    ss_res = np.sum(
        error ** 2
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

        r2 = (
            1.0 -
            ss_res /
            ss_tot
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

    print(
        "\n" + "=" * 90
    )

    print(
        "RUL RANGE PERFORMANCE"
    )

    print(
        "=" * 90
    )

    ranges = [

        (
            "0-20",
            (y_true >= 0) &
            (y_true <= 20)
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

    print()

    print(
        f"{'Range':<12}"
        f"{'Samples':<10}"
        f"{'MAE':<15}"
        f"{'RMSE':<15}"
        f"{'Actual Mean':<15}"
        f"{'Pred Mean':<15}"
    )

    print(
        "-" * 82
    )

    range_results = []

    for range_name, mask in ranges:

        count = int(
            np.sum(mask)
        )

        if count == 0:

            continue

        actual = (
            y_true[mask]
        )

        predicted = (
            y_pred[mask]
        )

        range_mae = np.mean(
            np.abs(
                actual -
                predicted
            )
        )

        range_rmse = np.sqrt(
            np.mean(
                (
                    actual -
                    predicted
                ) ** 2
            )
        )

        actual_mean = np.mean(
            actual
        )

        predicted_mean = np.mean(
            predicted
        )

        print(

            f"{range_name:<12}"

            f"{count:<10}"

            f"{range_mae:<15.4f}"

            f"{range_rmse:<15.4f}"

            f"{actual_mean:<15.4f}"

            f"{predicted_mean:<15.4f}"
        )

        range_results.append(
            {
                "range": range_name,
                "samples": count,
                "mae": range_mae,
                "rmse": range_rmse,
                "actual_mean": actual_mean,
                "pred_mean": predicted_mean
            }
        )

    return range_results


# ============================================================
# BALANCED MAE / RMSE
# ============================================================

def calculate_balanced_metrics(
    y_true,
    y_pred
):

    ranges = [

        (
            "0-20",
            (y_true >= 0) &
            (y_true <= 20)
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

    maes = []
    rmses = []

    for _, mask in ranges:

        if np.sum(mask) == 0:

            continue

        actual = y_true[mask]
        predicted = y_pred[mask]

        mae = np.mean(
            np.abs(
                actual -
                predicted
            )
        )

        rmse = np.sqrt(
            np.mean(
                (
                    actual -
                    predicted
                ) ** 2
            )
        )

        maes.append(mae)
        rmses.append(rmse)

    if len(maes) == 0:

        return 0.0, 0.0

    balanced_mae = np.mean(
        maes
    )

    balanced_rmse = np.mean(
        rmses
    )

    return (
        balanced_mae,
        balanced_rmse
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

    errors = (
        predictions -
        y_test
    )

    prediction_df = pd.DataFrame(

        {
            "actual_rul":
                y_test,

            "predicted_rul":
                predictions,

            "error":
                errors,

            "absolute_error":
                np.abs(errors)
        }
    )

    prediction_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    print(
        "\n✓ Predictions saved to:"
    )

    print(
        PREDICTION_PATH
    )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_history(
    history
):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(
        0,
        "epoch",
        np.arange(
            1,
            len(history_df) + 1
        )
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    print(
        "\n✓ Training history saved to:"
    )

    print(
        HISTORY_PATH
    )


# ============================================================
# FIRST 20 PREDICTIONS
# ============================================================

def print_first_predictions(
    y_test,
    predictions
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FIRST 20 PREDICTIONS"
    )

    print(
        "=" * 70
    )

    print(
        "\nNo.    Actual RUL    "
        "Predicted RUL    Error"
    )

    print(
        "-" * 60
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

        error = (
            predicted -
            actual
        )

        print(

            f"{i:<7}"

            f"{actual:<14.2f}"

            f"{predicted:<17.2f}"

            f"{error:.2f}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # ========================================================
    # LOAD
    # ========================================================

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    ) = load_data()

    # ========================================================
    # IMPORTANT
    #
    # NO [-5,5] CLIPPING
    #
    # We intentionally do NOT perform:
    #
    # np.clip(X, -5, 5)
    #
    # because the previous run showed severe distribution
    # differences between train and validation/test.
    #
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "FEATURE CLIPPING"
    )

    print(
        "=" * 70
    )

    print(
        "\n✓ No arbitrary [-5, 5] clipping applied."
    )

    # ========================================================
    # VALIDATE
    # ========================================================

    validate_data(

        X_train,
        y_train,

        X_validation,
        y_validation,

        X_test,
        y_test
    )

    # ========================================================
    # DISTRIBUTIONS
    # ========================================================

    print_distribution(

        y_train,

        "REBALANCED TRAINING RUL DISTRIBUTION"
    )

    print_distribution(

        y_validation,

        "VALIDATION RUL DISTRIBUTION"
    )

    print_distribution(

        y_test,

        "TEST RUL DISTRIBUTION"
    )

    # ========================================================
    # BUILD MODEL
    # ========================================================

    model = build_model()

    # ========================================================
    # TRAIN
    # ========================================================

    history = train_model(

        model,

        X_train,

        y_train,

        X_validation,

        y_validation
    )

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    save_history(
        history
    )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING BEST MODEL"
    )

    print(
        "=" * 70
    )

    if MODEL_PATH.exists():

        model = (
            tf.keras.models.load_model(
                MODEL_PATH
            )
        )

        print(
            "✓ Best model loaded:"
        )

        print(
            MODEL_PATH
        )

    else:

        print(
            "\nWARNING:"
        )

        print(
            "Best checkpoint was not found."
        )

        print(
            "Using current model."
        )

    # ========================================================
    # TEST EVALUATION
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "TEST SET EVALUATION"
    )

    print(
        "=" * 70
    )

    test_results = (
        model.evaluate(

            X_test,

            y_test,

            batch_size=BATCH_SIZE,

            verbose=1
        )
    )

    print(
        "\nKeras Test Results:"
    )

    for metric_name, value in zip(

        model.metrics_names,

        test_results
    ):

        print(
            f"{metric_name}: "
            f"{value:.6f}"
        )

    # ========================================================
    # PREDICTIONS
    # ========================================================

    print(
        "\nGenerating predictions..."
    )

    predictions = (
        model.predict(

            X_test,

            batch_size=BATCH_SIZE,

            verbose=1
        )
        .flatten()
    )

    # ========================================================
    # CLIP PREDICTED RUL ONLY
    # ========================================================

    predictions = np.clip(

        predictions,

        RUL_MIN,

        RUL_MAX
    )

    # ========================================================
    # METRICS
    # ========================================================

    (
        mse,
        rmse,
        mae,
        r2
    ) = calculate_metrics(

        y_test,

        predictions
    )

    # ========================================================
    # BALANCED METRICS
    # ========================================================

    (
        balanced_mae,
        balanced_rmse
    ) = calculate_balanced_metrics(

        y_test,

        predictions
    )

    # ========================================================
    # PREDICTION STATISTICS
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "PREDICTION STATISTICS"
    )

    print(
        "=" * 70
    )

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

    # ========================================================
    # FINAL METRICS
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL TEST METRICS"
    )

    print(
        "=" * 70
    )

    print(
        f"\nTest MSE          : "
        f"{mse:.4f}"
    )

    print(
        f"Test RMSE         : "
        f"{rmse:.4f}"
    )

    print(
        f"Test MAE          : "
        f"{mae:.4f}"
    )

    print(
        f"Test R²           : "
        f"{r2:.4f}"
    )

    print(
        f"Balanced MAE      : "
        f"{balanced_mae:.4f}"
    )

    print(
        f"Balanced RMSE     : "
        f"{balanced_rmse:.4f}"
    )

    # ========================================================
    # RUL RANGE PERFORMANCE
    # ========================================================

    evaluate_rul_ranges(

        y_test,

        predictions
    )

    # ========================================================
    # FIRST 20
    # ========================================================

    print_first_predictions(

        y_test,

        predictions
    )

    # ========================================================
    # SAVE
    # ========================================================

    save_predictions(

        y_test,

        predictions
    )

    # ========================================================
    # FINAL
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "REBALANCED TRAINING COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        "\n✓ Model saved to:"
    )

    print(
        MODEL_PATH
    )

    print(
        "\n✓ Predictions saved to:"
    )

    print(
        PREDICTION_PATH
    )

    print(
        "\n✓ Training history saved to:"
    )

    print(
        HISTORY_PATH
    )

    print(
        "\nFINAL METRICS:"
    )

    print(
        f"RMSE           : "
        f"{rmse:.4f}"
    )

    print(
        f"MAE            : "
        f"{mae:.4f}"
    )

    print(
        f"R²             : "
        f"{r2:.4f}"
    )

    print(
        f"Balanced MAE   : "
        f"{balanced_mae:.4f}"
    )

    print(
        f"Balanced RMSE  : "
        f"{balanced_rmse:.4f}"
    )