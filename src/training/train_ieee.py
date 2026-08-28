from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# PROJECT PATHS
# ============================================================

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = SRC_DIR.parent

sys.path.insert(0, str(SRC_DIR))

from models.hybrid_transformer_bilstm import build_hybrid_model


# ============================================================
# DIRECTORIES
# ============================================================

CLEAN_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
)

MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm_ieee_clean.keras"
)

PREDICTION_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee_clean"
)

PREDICTION_PATH = (
    PREDICTION_DIR
    / "predictions.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 30
NUM_FEATURES = 20

BATCH_SIZE = 32
EPOCHS = 100

LEARNING_RATE = 1e-4

RUL_MIN = 0.0
RUL_MAX = 125.0

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# RUL NORMALIZATION
# ============================================================

def normalize_rul(y):

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return (
        (y - RUL_MIN)
        / (RUL_MAX - RUL_MIN)
    )


def denormalize_rul(y):

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return (
        y
        * (RUL_MAX - RUL_MIN)
        + RUL_MIN
    )


# ============================================================
# LOAD CLEAN DATA
# ============================================================

def load_data():

    print("\n" + "=" * 70)
    print("LOADING IEEE PHM 2012 CLEAN DATA")
    print("=" * 70)

    if not CLEAN_DIR.exists():

        raise FileNotFoundError(
            f"\nClean sequence directory not found:\n{CLEAN_DIR}"
        )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nLoading CLEAN balanced training data...")

    X_train = np.load(
        CLEAN_DIR / "X_train.npy"
    ).astype(np.float32)

    y_train = np.load(
        CLEAN_DIR / "y_train.npy"
    ).astype(np.float32)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    print("Loading CLEAN validation data...")

    X_validation = np.load(
        CLEAN_DIR / "X_validation.npy"
    ).astype(np.float32)

    y_validation = np.load(
        CLEAN_DIR / "y_validation.npy"
    ).astype(np.float32)

    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    print("Loading CLEAN test data...")

    X_test = np.load(
        CLEAN_DIR / "X_test.npy"
    ).astype(np.float32)

    y_test = np.load(
        CLEAN_DIR / "y_test.npy"
    ).astype(np.float32)

    print("\nShapes:")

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
# VALIDATE DATA
# ============================================================

def validate_data(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test
):

    print("\n" + "=" * 70)
    print("VALIDATING CLEAN DATA")
    print("=" * 70)

    datasets = [
        (
            "Training",
            X_train,
            y_train
        ),
        (
            "Validation",
            X_validation,
            y_validation
        ),
        (
            "Test",
            X_test,
            y_test
        )
    ]

    for name, X, y in datasets:

        print(f"\n{name}:")

        print(
            "X shape:",
            X.shape
        )

        print(
            "y shape:",
            y.shape
        )

        if X.ndim != 3:

            raise ValueError(
                f"{name}: X must be 3-dimensional."
            )

        if X.shape[1] != WINDOW_SIZE:

            raise ValueError(
                f"{name}: expected window size "
                f"{WINDOW_SIZE}, got {X.shape[1]}"
            )

        if X.shape[2] != NUM_FEATURES:

            raise ValueError(
                f"{name}: expected "
                f"{NUM_FEATURES} features, "
                f"got {X.shape[2]}"
            )

        if len(X) != len(y):

            raise ValueError(
                f"{name}: X/y length mismatch."
            )

        if not np.isfinite(X).all():

            raise ValueError(
                f"{name}: X contains NaN or Inf."
            )

        if not np.isfinite(y).all():

            raise ValueError(
                f"{name}: y contains NaN or Inf."
            )

        if y.min() < RUL_MIN:

            raise ValueError(
                f"{name}: RUL below {RUL_MIN}."
            )

        if y.max() > RUL_MAX:

            raise ValueError(
                f"{name}: RUL above {RUL_MAX}."
            )

        print("✓ Valid")

        print(
            "X min:",
            float(X.min())
        )

        print(
            "X max:",
            float(X.max())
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
            "RUL min:",
            float(y.min())
        )

        print(
            "RUL max:",
            float(y.max())
        )

        print(
            "RUL mean:",
            float(y.mean())
        )


# ============================================================
# CHECK CLEAN NORMALIZATION
# ============================================================

def check_normalization(X_train):

    print("\n" + "=" * 70)
    print("CHECKING CLEAN INPUT DATA")
    print("=" * 70)

    print(
        "Minimum:",
        float(X_train.min())
    )

    print(
        "Maximum:",
        float(X_train.max())
    )

    print(
        "Mean:",
        float(X_train.mean())
    )

    print(
        "Std:",
        float(X_train.std())
    )

    print(
        "\n✓ Clean input data loaded directly."
    )

    print(
        "✓ No second normalization is applied."
    )


# ============================================================
# RUL DISTRIBUTION
# ============================================================

def print_rul_distribution(
    y,
    title
):

    print("\n" + "=" * 70)
    print(title.upper())
    print("=" * 70)

    ranges = {

        "0-20": (
            (y >= 0)
            & (y <= 20)
        ),

        "21-50": (
            (y > 20)
            & (y <= 50)
        ),

        "51-100": (
            (y > 50)
            & (y <= 100)
        ),

        "101-124": (
            (y > 100)
            & (y < 125)
        ),

        "125": (
            y == 125
        )
    }

    for name, mask in ranges.items():

        print(
            f"{name:<10}: {int(mask.sum())}"
        )

    print(
        "Total     :",
        len(y)
    )

    print(
        "Minimum   :",
        float(y.min())
    )

    print(
        "Maximum   :",
        float(y.max())
    )

    print(
        "Mean      :",
        float(y.mean())
    )

    print(
        "Std       :",
        float(y.std())
    )


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    print("\n" + "=" * 70)
    print("BUILDING HYBRID TRANSFORMER-BiLSTM MODEL")
    print("=" * 70)

    # IMPORTANT:
    # Your actual function accepts:
    #
    # sequence_length
    # num_features
    # d_model
    # num_heads
    # ff_dim
    # lstm_units
    # dropout
    #
    # It does NOT accept input_shape.

    model = build_hybrid_model(
        sequence_length=WINDOW_SIZE,
        num_features=NUM_FEATURES
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    loss = tf.keras.losses.Huber(
        delta=0.05
    )

    model.compile(
        optimizer=optimizer,
        loss=loss,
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
# CALLBACKS
# ============================================================

def create_callbacks():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            mode="min",
            verbose=1
        )
    ]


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
    print("TRAINING CONFIGURATION")
    print("=" * 70)

    print(
        "Training samples  :",
        len(X_train)
    )

    print(
        "Validation samples:",
        len(X_validation)
    )

    print(
        "Window size       :",
        WINDOW_SIZE
    )

    print(
        "Features           :",
        NUM_FEATURES
    )

    print(
        "Batch size         :",
        BATCH_SIZE
    )

    print(
        "Epochs             :",
        EPOCHS
    )

    print(
        "Learning rate      :",
        LEARNING_RATE
    )

    print(
        "Target range       : [0, 125]"
    )

    print(
        "Normalized target  : [0, 1]"
    )

    print(
        "Loss               : Huber"
    )

    # --------------------------------------------------------
    # ONLY TARGET IS NORMALIZED HERE
    # --------------------------------------------------------

    y_train_normalized = normalize_rul(
        y_train
    )

    y_validation_normalized = normalize_rul(
        y_validation
    )

    print("\nNormalized target range:")

    print(
        "Training  :",
        float(y_train_normalized.min()),
        float(y_train_normalized.max())
    )

    print(
        "Validation:",
        float(y_validation_normalized.min()),
        float(y_validation_normalized.max())
    )

    callbacks = create_callbacks()

    print("\nStarting training...\n")

    history = model.fit(

        X_train,

        y_train_normalized,

        validation_data=(
            X_validation,
            y_validation_normalized
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        shuffle=True,

        verbose=1
    )

    return history


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def generate_predictions(
    model,
    X_test
):

    print("\n" + "=" * 70)
    print("GENERATING PREDICTIONS")
    print("=" * 70)

    predictions_normalized = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    predictions_normalized = np.asarray(
        predictions_normalized,
        dtype=np.float32
    ).reshape(-1)

    # Keep predictions in normalized target range.
    predictions_normalized = np.clip(
        predictions_normalized,
        0.0,
        1.0
    )

    predictions = denormalize_rul(
        predictions_normalized
    )

    return predictions


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    y_test,
    predictions
):

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print("\nActual RUL:")

    print(
        "Minimum:",
        float(y_test.min())
    )

    print(
        "Maximum:",
        float(y_test.max())
    )

    print(
        "Mean:",
        float(y_test.mean())
    )

    print("\nPredicted RUL:")

    print(
        "Minimum:",
        float(predictions.min())
    )

    print(
        "Maximum:",
        float(predictions.max())
    )

    print(
        "Mean:",
        float(predictions.mean())
    )

    print(
        "Std:",
        float(predictions.std())
    )

    print("\n----------------------------------------")

    print(
        f"Test MSE  : {mse:.4f}"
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

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2
    }


# ============================================================
# RANGE-WISE EVALUATION
# ============================================================

def evaluate_by_rul_range(
    y_test,
    predictions
):

    print("\n" + "=" * 70)
    print("RANGE-WISE TEST PERFORMANCE")
    print("=" * 70)

    ranges = {

        "0-20": (
            (y_test >= 0)
            & (y_test <= 20)
        ),

        "21-50": (
            (y_test > 20)
            & (y_test <= 50)
        ),

        "51-100": (
            (y_test > 50)
            & (y_test <= 100)
        ),

        "101-124": (
            (y_test > 100)
            & (y_test < 125)
        ),

        "125": (
            y_test == 125
        )
    }

    print(
        f"\n{'Range':<12}"
        f"{'Samples':<10}"
        f"{'MAE':<12}"
        f"{'RMSE':<12}"
        f"{'Actual Mean':<15}"
        f"{'Pred Mean':<15}"
    )

    print("-" * 75)

    for name, mask in ranges.items():

        count = int(mask.sum())

        if count == 0:
            continue

        actual = y_test[mask]

        predicted = predictions[mask]

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        print(
            f"{name:<12}"
            f"{count:<10}"
            f"{mae:<12.4f}"
            f"{rmse:<12.4f}"
            f"{actual.mean():<15.4f}"
            f"{predicted.mean():<15.4f}"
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

    error = (
        predictions
        - y_test
    )

    result = pd.DataFrame({

        "actual_RUL":
            y_test,

        "predicted_RUL":
            predictions,

        "error":
            error,

        "absolute_error":
            np.abs(error)
    })

    result.to_csv(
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
# SAMPLE PREDICTIONS
# ============================================================

def print_sample_predictions(
    y_test,
    predictions,
    count=20
):

    print("\n" + "=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)

    print(
        f"\n{'No.':<8}"
        f"{'Actual RUL':<15}"
        f"{'Predicted RUL':<18}"
        f"{'Error':<15}"
    )

    print("-" * 56)

    for i in range(
        min(count, len(y_test))
    ):

        error = (
            predictions[i]
            - y_test[i]
        )

        print(
            f"{i + 1:<8}"
            f"{y_test[i]:<15.2f}"
            f"{predictions[i]:<18.2f}"
            f"{error:<15.2f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("IEEE PHM 2012 — CLEAN TRAINING PIPELINE")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load clean dataset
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
    # 2. Validate
    # --------------------------------------------------------

    validate_data(
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    )

    # --------------------------------------------------------
    # 3. Check normalization
    # --------------------------------------------------------

    check_normalization(
        X_train
    )

    # --------------------------------------------------------
    # 4. Print RUL distributions
    # --------------------------------------------------------

    print_rul_distribution(
        y_train,
        "Training Distribution"
    )

    print_rul_distribution(
        y_validation,
        "Validation Distribution"
    )

    print_rul_distribution(
        y_test,
        "Test Distribution"
    )

    # --------------------------------------------------------
    # 5. Build model
    # --------------------------------------------------------

    model = build_model()

    # --------------------------------------------------------
    # 6. Train
    # --------------------------------------------------------

    train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # 7. Load best model
    # --------------------------------------------------------

    if MODEL_PATH.exists():

        print(
            "\n✓ Loading best saved model..."
        )

        model = tf.keras.models.load_model(
            MODEL_PATH
        )

    # --------------------------------------------------------
    # 8. Predict
    # --------------------------------------------------------

    predictions = generate_predictions(
        model,
        X_test
    )

    # --------------------------------------------------------
    # 9. Evaluate
    # --------------------------------------------------------

    metrics = evaluate_model(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # 10. Range-wise evaluation
    # --------------------------------------------------------

    evaluate_by_rul_range(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # 11. Save predictions
    # --------------------------------------------------------

    save_predictions(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # 12. Sample predictions
    # --------------------------------------------------------

    print_sample_predictions(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # 13. Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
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

    print("\nFINAL METRICS:")

    print(
        f"RMSE: {metrics['rmse']:.4f}"
    )

    print(
        f"MAE : {metrics['mae']:.4f}"
    )

    print(
        f"R²  : {metrics['r2']:.4f}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()