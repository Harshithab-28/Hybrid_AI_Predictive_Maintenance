import os
import sys
import numpy as np
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

SRC_DIR = os.path.join(PROJECT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "sequences",
    "ieee_clean"
)

# If your actual directory contains "ieee_improved", use this automatically
if not os.path.exists(DATA_DIR):
    DATA_DIR = os.path.join(
        PROJECT_DIR,
        "data",
        "sequences",
        "ieee",
        "clean"
    )

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models",
    "hybrid_transformer_bilstm"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "ieee_improved_v3"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hybrid_transformer_bilstm_ieee_improved_v3.keras"
)

PREDICTION_PATH = os.path.join(
    OUTPUT_DIR,
    "predictions.csv"
)

# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - IMPROVED V3")
print("LOW-RUL WEIGHTED TRAINING")
print("=" * 70)

print("\nProject:")
print(PROJECT_DIR)

print("\nData:")
print(DATA_DIR)

# ============================================================
# IMPORT MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING HYBRID TRANSFORMER-BILSTM")
print("=" * 70)

try:
    from models.hybrid_transformer_bilstm import build_hybrid_model

    print("✓ Hybrid Transformer-BiLSTM imported successfully")

except Exception as e:
    print("ERROR importing model:")
    print(e)
    sys.exit(1)

# ============================================================
# FIND DATA
# ============================================================

def find_file(filename):
    candidates = [
        os.path.join(DATA_DIR, filename),
        os.path.join(PROJECT_DIR, "data", "sequences", "ieee_clean", filename),
        os.path.join(PROJECT_DIR, "data", "sequences", "ieee", "clean", filename),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return None


train_x_path = find_file("X_train.npy")
train_y_path = find_file("y_train.npy")

val_x_path = find_file("X_validation.npy")
val_y_path = find_file("y_validation.npy")

test_x_path = find_file("X_test.npy")
test_y_path = find_file("y_test.npy")

required = {
    "X_train": train_x_path,
    "y_train": train_y_path,
    "X_validation": val_x_path,
    "y_validation": val_y_path,
    "X_test": test_x_path,
    "y_test": test_y_path,
}

for name, path in required.items():

    if path is None:
        print(f"ERROR: {name}.npy not found")
        print("Search location:")
        print(PROJECT_DIR)
        sys.exit(1)

    print(f"✓ {name}.npy")

# ============================================================
# LOAD DATA
# ============================================================

X_train = np.load(train_x_path).astype(np.float32)
y_train = np.load(train_y_path).astype(np.float32)

X_val = np.load(val_x_path).astype(np.float32)
y_val = np.load(val_y_path).astype(np.float32)

X_test = np.load(test_x_path).astype(np.float32)
y_test = np.load(test_y_path).astype(np.float32)

print("\nShapes:")
print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("X_val   :", X_val.shape)
print("y_val   :", y_val.shape)

print("X_test  :", X_test.shape)
print("y_test  :", y_test.shape)

# ============================================================
# VALIDATION
# ============================================================

if X_train.ndim != 3:
    raise ValueError("X_train must be 3-dimensional")

if X_val.ndim != 3:
    raise ValueError("X_val must be 3-dimensional")

if X_test.ndim != 3:
    raise ValueError("X_test must be 3-dimensional")

if X_train.shape[2] != X_val.shape[2]:
    raise ValueError("Train/validation sensor count mismatch")

if X_train.shape[2] != X_test.shape[2]:
    raise ValueError("Train/test sensor count mismatch")

print("\n✓ Data dimensions valid")

print("\nRUL statistics:")

print(
    "Train:",
    np.min(y_train),
    np.max(y_train),
    np.mean(y_train)
)

print(
    "Validation:",
    np.min(y_val),
    np.max(y_val),
    np.mean(y_val)
)

print(
    "Test:",
    np.min(y_test),
    np.max(y_test),
    np.mean(y_test)
)

# ============================================================
# NORMALIZE TARGET
# ============================================================

RUL_MAX = 125.0

y_train_norm = np.clip(y_train / RUL_MAX, 0.0, 1.0)
y_val_norm = np.clip(y_val / RUL_MAX, 0.0, 1.0)

print("\n✓ RUL normalized to 0-1")

# ============================================================
# LOW-RUL WEIGHTS
# ============================================================

def create_sample_weights(y):

    """
    Give more importance to low-RUL samples.

    RUL:
    0-20     -> highest weight
    21-50    -> high weight
    51-80    -> medium weight
    81-110   -> normal
    111-125  -> lower weight
    """

    weights = np.ones_like(y, dtype=np.float32)

    weights[y <= 20] = 8.0

    weights[(y > 20) & (y <= 50)] = 5.0

    weights[(y > 50) & (y <= 80)] = 3.0

    weights[(y > 80) & (y <= 110)] = 1.5

    weights[y > 110] = 0.8

    return weights


sample_weights = create_sample_weights(y_train)

print("\n" + "=" * 70)
print("LOW-RUL SAMPLE WEIGHTS")
print("=" * 70)

for low, high in [
    (0, 20),
    (21, 50),
    (51, 80),
    (81, 110),
    (111, 125)
]:

    mask = (y_train >= low) & (y_train <= high)

    if np.sum(mask) > 0:
        print(
            f"{low:3d}-{high:3d}: "
            f"{np.sum(mask):5d} samples | "
            f"weight={sample_weights[mask][0]:.1f}"
        )

# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MODEL")
print("=" * 70)

sequence_length = X_train.shape[1]
num_sensors = X_train.shape[2]

print(f"Sequence length : {sequence_length}")
print(f"Number sensors  : {num_sensors}")

try:
    model = build_hybrid_model(
        sequence_length=sequence_length,
        num_sensors=num_sensors
    )
    print("✓ Model created using sequence_length + num_sensors")

except TypeError:

    try:
        model = build_hybrid_model(
            seq_length=sequence_length,
            num_features=num_sensors
        )
        print("✓ Model created using seq_length + num_features")

    except TypeError:

        try:
            model = build_hybrid_model(
                sequence_length,
                num_sensors
            )
            print("✓ Model created using positional arguments")

        except TypeError:

            model = build_hybrid_model()
            print("✓ Model created using default arguments")

print("\n✓ Model successfully created")

model.summary()
# ============================================================
# CUSTOM WEIGHTED LOSS
# ============================================================

def weighted_rul_loss(y_true, y_pred):

    error = y_true - y_pred

    abs_error = tf.abs(error)

    squared_error = tf.square(error)

    # Increase penalty for low RUL
    low_rul_weight = (
        1.0
        + 4.0 * tf.exp(-8.0 * y_true)
    )

    # Smooth combination of MAE and MSE
    loss = (
        0.7 * abs_error +
        0.3 * squared_error
    )

    return tf.reduce_mean(
        low_rul_weight * loss
    )

# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=3e-4,
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,
    loss=weighted_rul_loss,
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(name="mae"),
        tf.keras.metrics.RootMeanSquaredError(name="rmse")
    ]
)

print("\n✓ Model compiled")

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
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
        min_lr=1e-6,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING V3 TRAINING")
print("=" * 70)

history = model.fit(
    X_train,
    y_train_norm,
    validation_data=(
        X_val,
        y_val_norm
    ),

    sample_weight=sample_weights,

    epochs=100,

    batch_size=32,

    shuffle=True,

    callbacks=callbacks,

    verbose=1
)

# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)

try:

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "weighted_rul_loss": weighted_rul_loss
        },
        compile=False
    )

    print("✓ Best model loaded")

except Exception as e:

    print("Could not reload model.")
    print(e)

# ============================================================
# TEST PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

pred_norm = model.predict(
    X_test,
    batch_size=32,
    verbose=1
).reshape(-1)

# Convert normalized prediction to real RUL
pred_rul = pred_norm * RUL_MAX

pred_rul = np.clip(
    pred_rul,
    0.0,
    RUL_MAX
)

# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    pred_rul
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        pred_rul
    )
)

r2 = r2_score(
    y_test,
    pred_rul
)

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

print("\nPrediction statistics:")

print(
    f"Minimum : {np.min(pred_rul):.4f}"
)

print(
    f"Maximum : {np.max(pred_rul):.4f}"
)

print(
    f"Mean    : {np.mean(pred_rul):.4f}"
)

print(
    f"Std     : {np.std(pred_rul):.4f}"
)

# ============================================================
# RANGE-WISE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("RANGE-WISE PERFORMANCE")
print("=" * 70)

ranges = [
    ("0-20", 0, 20),
    ("21-50", 21, 50),
    ("51-100", 51, 100),
    ("101-124", 101, 124),
    ("125", 125, 125)
]

print(
    f"{'Range':<12}"
    f"{'Samples':<10}"
    f"{'MAE':<12}"
    f"{'RMSE':<12}"
    f"{'Actual Mean':<15}"
    f"{'Pred Mean':<15}"
)

for name, low, high in ranges:

    mask = (
        (y_test >= low) &
        (y_test <= high)
    )

    if np.sum(mask) == 0:
        continue

    actual = y_test[mask]
    predicted = pred_rul[mask]

    range_mae = mean_absolute_error(
        actual,
        predicted
    )

    range_rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    print(
        f"{name:<12}"
        f"{np.sum(mask):<10}"
        f"{range_mae:<12.4f}"
        f"{range_rmse:<12.4f}"
        f"{np.mean(actual):<15.4f}"
        f"{np.mean(predicted):<15.4f}"
    )

# ============================================================
# SAVE PREDICTIONS
# ============================================================

import pandas as pd

prediction_df = pd.DataFrame({

    "Actual_RUL": y_test,

    "Predicted_RUL": pred_rul,

    "Error": pred_rul - y_test,

    "Absolute_Error": np.abs(
        pred_rul - y_test
    )
})

prediction_df.to_csv(
    PREDICTION_PATH,
    index=False
)

print("\n✓ Predictions saved:")
print(PREDICTION_PATH)

# ============================================================
# FIRST 20
# ============================================================

print("\n" + "=" * 70)
print("FIRST 20 PREDICTIONS")
print("=" * 70)

for i in range(
    min(20, len(y_test))
):

    print(
        f"{i+1:<4}"
        f"Actual={y_test[i]:8.2f} "
        f"Predicted={pred_rul[i]:8.2f} "
        f"Error={pred_rul[i]-y_test[i]:8.2f}"
    )

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("V3 TRAINING COMPLETED")
print("=" * 70)

print(f"\nRMSE: {rmse:.4f}")
print(f"MAE : {mae:.4f}")
print(f"R²  : {r2:.4f}")

print("\nMODEL:")
print(MODEL_PATH)

print("\nPREDICTIONS:")
print(PREDICTION_PATH)

print("\n✓ IEEE Improved V3 completed.")