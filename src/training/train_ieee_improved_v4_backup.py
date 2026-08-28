import os
import sys
import glob
import inspect
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\HARSHITHA\Downloads\ALL PROJECTS\Hybrid-Predictive-Maintenance"

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "sequences",
    "ieee_clean"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "hybrid_transformer_bilstm"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "ieee_improved_v4"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - IMPROVED V4")
print("LOW-RUL FOCUSED HYBRID TRANSFORMER-BILSTM")
print("=" * 70)


# ============================================================
# FIND DATASET FILES
# ============================================================

print("\nSearching for dataset files...")

all_npy = glob.glob(
    os.path.join(DATA_DIR, "**", "*.npy"),
    recursive=True
)

for f in all_npy:
    print("FOUND:", f)


def find_file(filename):

    matches = [
        f for f in all_npy
        if os.path.basename(f).lower() == filename.lower()
    ]

    if not matches:
        return None

    return matches[0]


train_x_file = find_file("X_train.npy")
train_y_file = find_file("y_train.npy")

val_x_file = find_file("X_validation.npy")
val_y_file = find_file("y_validation.npy")

test_x_file = find_file("X_test.npy")
test_y_file = find_file("y_test.npy")


# ============================================================
# CHECK FILES
# ============================================================

required = {
    "X_train": train_x_file,
    "y_train": train_y_file,
    "X_validation": val_x_file,
    "y_validation": val_y_file,
    "X_test": test_x_file,
    "y_test": test_y_file
}

print("\nDataset files:")

for name, path in required.items():

    if path is None:
        print("MISSING:", name)

    else:
        print("✓", name, "->", path)


missing = [
    name
    for name, path in required.items()
    if path is None
]

if missing:

    print("\nERROR: Missing dataset files:")

    for x in missing:
        print(" -", x)

    print("\nExisting NPY files:")

    for f in all_npy:
        print(f)

    sys.exit(1)


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATA")
print("=" * 70)

X_train = np.load(train_x_file)
y_train = np.load(train_y_file)

X_val = np.load(val_x_file)
y_val = np.load(val_y_file)

X_test = np.load(test_x_file)
y_test = np.load(test_y_file)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val  :", X_val.shape)
print("y_val  :", y_val.shape)

print("X_test :", X_test.shape)
print("y_test :", y_test.shape)


# ============================================================
# VALIDATE DATA
# ============================================================

if X_train.ndim != 3:
    raise ValueError("X_train must be 3-dimensional")

if X_val.ndim != 3:
    raise ValueError("X_val must be 3-dimensional")

if X_test.ndim != 3:
    raise ValueError("X_test must be 3-dimensional")

if X_train.shape[1:] != X_val.shape[1:]:
    raise ValueError(
        f"Train/Validation mismatch: "
        f"{X_train.shape[1:]} vs {X_val.shape[1:]}"
    )

if X_train.shape[1:] != X_test.shape[1:]:
    raise ValueError(
        f"Train/Test mismatch: "
        f"{X_train.shape[1:]} vs {X_test.shape[1:]}"
    )

if len(X_train) != len(y_train):
    raise ValueError("X_train and y_train length mismatch")

if len(X_val) != len(y_val):
    raise ValueError("X_val and y_val length mismatch")

if len(X_test) != len(y_test):
    raise ValueError("X_test and y_test length mismatch")

print("\n✓ Data dimensions valid")


# ============================================================
# RUL STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("RUL STATISTICS")
print("=" * 70)

print(
    f"Train: "
    f"min={y_train.min():.2f}, "
    f"max={y_train.max():.2f}, "
    f"mean={y_train.mean():.2f}"
)

print(
    f"Validation: "
    f"min={y_val.min():.2f}, "
    f"max={y_val.max():.2f}, "
    f"mean={y_val.mean():.2f}"
)

print(
    f"Test: "
    f"min={y_test.min():.2f}, "
    f"max={y_test.max():.2f}, "
    f"mean={y_test.mean():.2f}"
)


# ============================================================
# NORMALIZE RUL
# ============================================================

MAX_RUL = 125.0

y_train_norm = np.clip(
    y_train / MAX_RUL,
    0.0,
    1.0
).astype(np.float32)

y_val_norm = np.clip(
    y_val / MAX_RUL,
    0.0,
    1.0
).astype(np.float32)


print("\n✓ RUL normalized to 0-1")


# ============================================================
# LOW-RUL SAMPLE WEIGHTS
# ============================================================

def create_sample_weights(y):

    weights = np.ones(
        len(y),
        dtype=np.float32
    )

    # Very low RUL
    weights[y <= 20] = 15.0

    # Low RUL
    weights[
        (y > 20) &
        (y <= 50)
    ] = 10.0

    # Medium-low RUL
    weights[
        (y > 50) &
        (y <= 80)
    ] = 5.0

    # Medium RUL
    weights[
        (y > 80) &
        (y <= 110)
    ] = 2.0

    # High RUL
    weights[y > 110] = 0.5

    return weights


sample_weights = create_sample_weights(y_train)


print("\n" + "=" * 70)
print("LOW-RUL SAMPLE WEIGHTS")
print("=" * 70)

weight_ranges = [
    (0, 20, 15.0),
    (21, 50, 10.0),
    (51, 80, 5.0),
    (81, 110, 2.0),
    (111, 125, 0.5)
]

for low, high, weight in weight_ranges:

    count = np.sum(
        (y_train >= low) &
        (y_train <= high)
    )

    print(
        f"{low:3d}-{high:3d}: "
        f"{count:5d} samples | "
        f"weight={weight}"
    )


# ============================================================
# IMPORT MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING HYBRID TRANSFORMER-BILSTM")
print("=" * 70)

# Make project root available
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Make src available
SRC_DIR = os.path.join(
    PROJECT_ROOT,
    "src"
)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


try:

    from src.models.hybrid_transformer_bilstm import (
        build_hybrid_model
    )

    print(
        "✓ Hybrid Transformer-BiLSTM "
        "imported successfully"
    )

except Exception as e:

    print("\nERROR importing model:")
    print(e)

    print("\nPython paths:")

    for p in sys.path:
        print(p)

    sys.exit(1)


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MODEL")
print("=" * 70)

sequence_length = X_train.shape[1]
num_features = X_train.shape[2]

print("Sequence length:", sequence_length)
print("Number of features:", num_features)

signature = inspect.signature(
    build_hybrid_model
)

print("Function:", signature)


# ------------------------------------------------------------
# IMPORTANT:
# Your function expects:
#
# sequence_length
# num_features
# d_model
# num_heads
# ff_dim
# lstm_units
# dropout
#
# NOT num_sensors
# ------------------------------------------------------------

parameters = signature.parameters


if (
    "sequence_length" in parameters and
    "num_features" in parameters
):

    model = build_hybrid_model(
        sequence_length=sequence_length,
        num_features=num_features,
        d_model=64,
        num_heads=4,
        ff_dim=128,
        lstm_units=64,
        dropout=0.1
    )

elif (
    "sequence_length" in parameters and
    "num_sensors" in parameters
):

    # Compatibility fallback
    model = build_hybrid_model(
        sequence_length=sequence_length,
        num_sensors=num_features
    )

elif "num_features" in parameters:

    model = build_hybrid_model(
        num_features=num_features
    )

elif "num_sensors" in parameters:

    model = build_hybrid_model(
        num_sensors=num_features
    )

elif "n_features" in parameters:

    model = build_hybrid_model(
        n_features=num_features
    )

else:

    model = build_hybrid_model()


print("✓ Model created successfully")

print("Model input :", model.input_shape)
print("Model output:", model.output_shape)


# ============================================================
# LOW-RUL WEIGHTED HUBER LOSS
# ============================================================

@tf.keras.utils.register_keras_serializable(
    package="Custom"
)
def weighted_huber(y_true, y_pred):

    error = y_true - y_pred

    abs_error = tf.abs(error)

    delta = 0.08

    quadratic = tf.minimum(
        abs_error,
        delta
    )

    linear = (
        abs_error -
        quadratic
    )

    huber = (
        0.5 * tf.square(quadratic)
        +
        delta * linear
    )

    # Stronger focus on low RUL
    low_rul_weight = (
        1.0
        +
        5.0 *
        tf.exp(
            -8.0 * y_true
        )
    )

    return tf.reduce_mean(
        huber *
        low_rul_weight
    )


# ============================================================
# COMPILE
# ============================================================

print("\n" + "=" * 70)
print("COMPILING MODEL")
print("=" * 70)

optimizer = tf.keras.optimizers.Adam(
    learning_rate=7.5e-5,
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,
    loss=weighted_huber,
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        ),
        tf.keras.metrics.RootMeanSquaredError(
            name="rmse"
        )
    ]
)

print("✓ Model compiled")


# ============================================================
# MODEL PATH
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "hybrid_transformer_bilstm_ieee_improved_v4.keras"
)

print("\nModel will be saved to:")
print(model_path)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING V4")
print("=" * 70)

history = model.fit(
    X_train,
    y_train_norm,

    validation_data=(
        X_val,
        y_val_norm
    ),

    sample_weight=sample_weights,

    epochs=60,

    batch_size=32,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# LOAD BEST MODEL WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

if os.path.exists(model_path):

    try:

        model.load_weights(
            model_path
        )

        print(
            "✓ Best model weights loaded"
        )

    except Exception as e:

        print(
            "WARNING: Could not reload "
            "best weights:"
        )

        print(e)

else:

    print(
        "WARNING: Best model file "
        "was not found."
    )


# ============================================================
# TEST PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

raw_predictions = model.predict(
    X_test,
    batch_size=32,
    verbose=1
).reshape(-1)


print("\nRaw model output:")

print(
    f"Min : {raw_predictions.min():.6f}"
)

print(
    f"Max : {raw_predictions.max():.6f}"
)

print(
    f"Mean: {raw_predictions.mean():.6f}"
)


# ============================================================
# CONVERT NORMALIZED RUL
# ============================================================

if raw_predictions.max() <= 1.5:

    predictions = (
        raw_predictions *
        MAX_RUL
    )

    print(
        "\n⚠ Normalized RUL detected"
    )

    print(
        "✓ Converted normalized "
        "RUL to 0-125 scale"
    )

else:

    predictions = raw_predictions

    print(
        "\n✓ Output already in "
        "actual RUL scale"
    )


predictions = np.clip(
    predictions,
    0.0,
    MAX_RUL
)


# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


print("\n" + "=" * 70)
print("FINAL V4 TEST RESULTS")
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
    f"Minimum : {predictions.min():.4f}"
)

print(
    f"Maximum : {predictions.max():.4f}"
)

print(
    f"Mean    : {predictions.mean():.4f}"
)

print(
    f"Std     : {predictions.std():.4f}"
)


# ============================================================
# RANGE-WISE PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("RANGE-WISE PERFORMANCE")
print("=" * 70)

print(
    f"{'Range':<10}"
    f"{'Samples':<10}"
    f"{'MAE':<12}"
    f"{'RMSE':<12}"
    f"{'Actual Mean':<15}"
    f"{'Pred Mean':<15}"
)

test_ranges = [
    ("0-20", 0, 20),
    ("21-50", 21, 50),
    ("51-100", 51, 100),
    ("101-124", 101, 124),
    ("125", 125, 125)
]

for name, low, high in test_ranges:

    mask = (
        (y_test >= low) &
        (y_test <= high)
    )

    if np.sum(mask) == 0:
        continue

    actual = y_test[mask]

    pred = predictions[mask]

    range_mae = mean_absolute_error(
        actual,
        pred
    )

    range_rmse = np.sqrt(
        mean_squared_error(
            actual,
            pred
        )
    )

    print(
        f"{name:<10}"
        f"{len(actual):<10}"
        f"{range_mae:<12.4f}"
        f"{range_rmse:<12.4f}"
        f"{actual.mean():<15.4f}"
        f"{pred.mean():<15.4f}"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)

df = pd.DataFrame({

    "Actual_RUL":
        y_test,

    "Predicted_RUL":
        predictions,

    "Error":
        predictions - y_test,

    "Absolute_Error":
        np.abs(
            predictions - y_test
        )
})

df.to_csv(
    prediction_file,
    index=False
)

print("\n✓ Predictions saved:")
print(prediction_file)


# ============================================================
# FIRST 20 PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 20 PREDICTIONS")
print("=" * 70)

for i in range(
    min(
        20,
        len(y_test)
    )
):

    print(
        f"{i+1:<4}"
        f"Actual={y_test[i]:8.2f} "
        f"Predicted={predictions[i]:8.2f} "
        f"Error={predictions[i]-y_test[i]:8.2f}"
    )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    history_file,
    index=False
)

print("\n✓ Training history saved:")
print(history_file)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    f"\nRMSE: {rmse:.4f}"
)

print(
    f"MAE : {mae:.4f}"
)

print(
    f"R²  : {r2:.4f}"
)

print("\nMODEL:")
print(model_path)

print("\nPREDICTIONS:")
print(prediction_file)

print("\nHISTORY:")
print(history_file)

print("\n✓ IEEE Improved V4 completed.")