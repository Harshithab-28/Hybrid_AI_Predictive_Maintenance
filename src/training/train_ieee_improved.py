from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

# ============================================================
# PROJECT PATHS
# ============================================================

# train_ieee_improved.py
# Located at:
# src/training/train_ieee_improved.py

CURRENT_FILE = Path(__file__).resolve()

PROJECT_DIR = CURRENT_FILE.parents[2]
SRC_DIR = PROJECT_DIR / "src"

print("=" * 70)
print("IEEE PHM 2012 - IMPROVED TRAINING")
print("=" * 70)

print("\nProject directory:")
print(PROJECT_DIR)

print("\nSource directory:")
print(SRC_DIR)

# Add src to Python path
sys.path.insert(0, str(SRC_DIR))

# ============================================================
# MODEL IMPORT
# ============================================================

MODEL_SOURCE = (
    SRC_DIR
    / "models"
    / "hybrid_transformer_bilstm.py"
)

print("\nModel source:")
print(MODEL_SOURCE)

if not MODEL_SOURCE.exists():
    raise FileNotFoundError(
        f"\nModel source file not found:\n{MODEL_SOURCE}"
    )

from models.hybrid_transformer_bilstm import build_hybrid_model

print("✓ Hybrid Transformer-BiLSTM imported successfully")

# ============================================================
# DATA PATHS
# ============================================================

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_clean"
)

IMPROVED_DIR = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "ieee_improved"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "hybrid_transformer_bilstm"
)

PREDICTION_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "ieee_improved"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR
    / "hybrid_transformer_bilstm_ieee_improved.keras"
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

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ============================================================
# CHECK DATA
# ============================================================

print("\n" + "=" * 70)
print("CHECKING CLEAN DATA")
print("=" * 70)

required_files = [
    "X_train.npy",
    "y_train.npy",
    "X_validation.npy",
    "y_validation.npy",
    "X_test.npy",
    "y_test.npy",
]

for filename in required_files:

    file_path = DATA_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"\nRequired data file not found:\n{file_path}"
        )

    print("✓", filename)

# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING IEEE CLEAN DATA")
print("=" * 70)

X_train = np.load(
    DATA_DIR / "X_train.npy"
).astype(np.float32)

y_train = np.load(
    DATA_DIR / "y_train.npy"
).astype(np.float32)

X_validation = np.load(
    DATA_DIR / "X_validation.npy"
).astype(np.float32)

y_validation = np.load(
    DATA_DIR / "y_validation.npy"
).astype(np.float32)

X_test = np.load(
    DATA_DIR / "X_test.npy"
).astype(np.float32)

y_test = np.load(
    DATA_DIR / "y_test.npy"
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

# ============================================================
# VALIDATE DATA
# ============================================================

print("\n" + "=" * 70)
print("DATA VALIDATION")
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
    ),
]

for name, X, y in datasets:

    print(f"\n{name}")

    print(
        "X shape:",
        X.shape
    )

    print(
        "y shape:",
        y.shape
    )

    if np.isnan(X).any():

        raise ValueError(
            f"{name} X contains NaN"
        )

    if np.isinf(X).any():

        raise ValueError(
            f"{name} X contains Inf"
        )

    if np.isnan(y).any():

        raise ValueError(
            f"{name} y contains NaN"
        )

    if np.isinf(y).any():

        raise ValueError(
            f"{name} y contains Inf"
        )

    if X.shape[1] != WINDOW_SIZE:

        raise ValueError(
            f"{name} window size mismatch: "
            f"{X.shape[1]}"
        )

    if X.shape[2] != NUM_FEATURES:

        raise ValueError(
            f"{name} feature count mismatch: "
            f"{X.shape[2]}"
        )

    if len(X) != len(y):

        raise ValueError(
            f"{name} X/y length mismatch"
        )

    print("✓ Valid")

    print(
        "X min:",
        X.min()
    )

    print(
        "X max:",
        X.max()
    )

    print(
        "X mean:",
        X.mean()
    )

    print(
        "X std:",
        X.std()
    )

    print(
        "RUL min:",
        y.min()
    )

    print(
        "RUL max:",
        y.max()
    )

    print(
        "RUL mean:",
        y.mean()
    )

# ============================================================
# RUL NORMALIZATION
# ============================================================

def normalize_rul(y):

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return (
        y - RUL_MIN
    ) / (
        RUL_MAX - RUL_MIN
    )


def denormalize_rul(y):

    y = np.asarray(
        y,
        dtype=np.float32
    )

    return (
        y * (
            RUL_MAX - RUL_MIN
        )
    ) + RUL_MIN

# ============================================================
# NORMALIZE TARGET
# ============================================================

y_train_norm = normalize_rul(
    y_train
)

y_validation_norm = normalize_rul(
    y_validation
)

y_test_norm = normalize_rul(
    y_test
)

print("\n" + "=" * 70)
print("TARGET NORMALIZATION")
print("=" * 70)

print(
    "Training:",
    y_train_norm.min(),
    y_train_norm.max()
)

print(
    "Validation:",
    y_validation_norm.min(),
    y_validation_norm.max()
)

print(
    "Test:",
    y_test_norm.min(),
    y_test_norm.max()
)

# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING HYBRID TRANSFORMER-BILSTM")
print("=" * 70)

model = build_hybrid_model(
    sequence_length=WINDOW_SIZE,
    num_features=NUM_FEATURES
)

# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.Huber(
        delta=0.1
    ),
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        ),
        tf.keras.metrics.RootMeanSquaredError(
            name="rmse"
        ),
    ],
)

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        mode="min",
        verbose=1,
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        mode="min",
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    ),
]

# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = model.fit(

    X_train,
    y_train_norm,

    validation_data=(
        X_validation,
        y_validation_norm
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=callbacks,

    verbose=1,
)

# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Best model was not saved:\n{MODEL_PATH}"
    )

# Important:
# The model contains custom layers.
# We already imported the model module above,
# so Keras can deserialize the custom classes.

best_model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
)

print("✓ Best model loaded")

# ============================================================
# TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

pred_norm = best_model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1,
)

pred_norm = np.asarray(
    pred_norm
).reshape(-1)

# Prevent impossible normalized predictions
pred_norm = np.clip(
    pred_norm,
    0.0,
    1.0
)

pred_rul = denormalize_rul(
    pred_norm
)

# ============================================================
# METRICS
# ============================================================

errors = (
    y_test - pred_rul
)

mae = np.mean(
    np.abs(errors)
)

mse = np.mean(
    errors ** 2
)

rmse = np.sqrt(
    mse
)

ss_res = np.sum(
    errors ** 2
)

ss_tot = np.sum(
    (
        y_test
        - y_test.mean()
    ) ** 2
)

if ss_tot == 0:

    r2 = 0.0

else:

    r2 = (
        1
        - ss_res / ss_tot
    )

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(
    f"MAE  : {mae:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"R²   : {r2:.4f}"
)

# ============================================================
# PREDICTION STATISTICS
# ============================================================

print("\nPrediction statistics:")

print(
    "Minimum:",
    pred_rul.min()
)

print(
    "Maximum:",
    pred_rul.max()
)

print(
    "Mean:",
    pred_rul.mean()
)

print(
    "Std:",
    pred_rul.std()
)

print("\nActual statistics:")

print(
    "Minimum:",
    y_test.min()
)

print(
    "Maximum:",
    y_test.max()
)

print(
    "Mean:",
    y_test.mean()
)

print(
    "Std:",
    y_test.std()
)

print(
    "\nPredictions constant:",
    np.std(pred_rul) < 1e-6
)

# ============================================================
# RANGE-WISE EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("RANGE-WISE PERFORMANCE")
print("=" * 70)

ranges = [

    (
        "0-20",
        y_test <= 20
    ),

    (
        "21-50",
        (
            (y_test >= 21)
            &
            (y_test <= 50)
        )
    ),

    (
        "51-100",
        (
            (y_test >= 51)
            &
            (y_test <= 100)
        )
    ),

    (
        "101-124",
        (
            (y_test >= 101)
            &
            (y_test <= 124)
        )
    ),

    (
        "125",
        y_test == 125
    ),
]

print(
    f"{'Range':<12}"
    f"{'Samples':<10}"
    f"{'MAE':<12}"
    f"{'RMSE':<12}"
    f"{'Actual Mean':<15}"
    f"{'Pred Mean':<15}"
)

for range_name, mask in ranges:

    if np.sum(mask) == 0:

        continue

    actual = y_test[mask]

    predicted = pred_rul[mask]

    range_error = (
        actual - predicted
    )

    range_mae = np.mean(
        np.abs(range_error)
    )

    range_rmse = np.sqrt(
        np.mean(
            range_error ** 2
        )
    )

    print(
        f"{range_name:<12}"
        f"{np.sum(mask):<10}"
        f"{range_mae:<12.4f}"
        f"{range_rmse:<12.4f}"
        f"{actual.mean():<15.4f}"
        f"{predicted.mean():<15.4f}"
    )

# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_numbers = np.arange(
    1,
    len(y_test) + 1
)

prediction_data = np.column_stack(
    (
        prediction_numbers,
        y_test,
        pred_rul,
        errors,
        np.abs(errors),
    )
)

np.savetxt(

    PREDICTION_PATH,

    prediction_data,

    delimiter=",",

    header=(
        "No,"
        "Actual_RUL,"
        "Predicted_RUL,"
        "Error,"
        "Absolute_Error"
    ),

    comments="",

    fmt=[
        "%d",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
    ],
)

print("\n" + "=" * 70)

print(
    "✓ Predictions saved to:"
)

print(
    PREDICTION_PATH
)

# ============================================================
# FIRST 20 PREDICTIONS
# ============================================================

print("\nFirst 20 predictions:")

for i in range(
    min(20, len(y_test))
):

    print(

        f"{i + 1:<4}"
        f"Actual={y_test[i]:8.2f} "
        f"Predicted={pred_rul[i]:8.2f} "
        f"Error={errors[i]:8.2f}"

    )

# ============================================================
# FINAL PATHS
# ============================================================

print("\n" + "=" * 70)

print(
    "MODEL:"
)

print(
    MODEL_PATH
)

print(
    "\nPREDICTIONS:"
)

print(
    PREDICTION_PATH
)

print("\n" + "=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)