import os
import sys
import glob
import inspect
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# IEEE PHM 2012 - IMPROVED V5
# HYBRID TRANSFORMER-BILSTM
#
# IMPORTANT CHANGES FROM V4:
#
# 1. LINEAR RUL NORMALIZATION
#       RUL / TRAIN_RUL_MAX
#
# 2. NO LOG RUL TRANSFORMATION
#
# 3. NO AGGRESSIVE RUL SAMPLE WEIGHTS
#
# 4. TEMPORAL VALIDATION
#
# 5. TEST BEARING REMAINS COMPLETELY UNSEEN
#
# 6. FULL / UNCAPPED RUL
#
# 7. SAME EXISTING HYBRID TRANSFORMER-BILSTM
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - IMPROVED V5")
print("HYBRID TRANSFORMER-BILSTM")
print("FULL / UNCAPPED RUL")
print("LINEAR RUL NORMALIZATION")
print("TEMPORAL VALIDATION")
print("=" * 70)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    r"C:\Users\HARSHITHA\Downloads\ALL PROJECTS"
    r"\Hybrid-Predictive-Maintenance"
)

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
    "ieee_improved_v5"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

EPOCHS = 150

BATCH_SIZE = 32

LEARNING_RATE = 1e-4

RANDOM_SEED = 42

WINDOW_SIZE = 30

NUM_FEATURES = 20

VALIDATION_FRACTION = 0.20


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(RANDOM_SEED)

random.seed(RANDOM_SEED)

tf.random.set_seed(RANDOM_SEED)


# ============================================================
# FIND DATASET FILES
# ============================================================

print()
print("=" * 70)
print("SEARCHING DATASET FILES")
print("=" * 70)

print(
    "Data directory:",
    DATA_DIR
)


all_npy = glob.glob(
    os.path.join(
        DATA_DIR,
        "**",
        "*.npy"
    ),
    recursive=True
)


def find_file(filename):

    matches = [
        path
        for path in all_npy
        if os.path.basename(path).lower()
        == filename.lower()
    ]

    if not matches:
        return None

    return matches[0]


train_x_file = find_file(
    "X_train.npy"
)

train_y_file = find_file(
    "y_train.npy"
)

old_val_x_file = find_file(
    "X_validation.npy"
)

old_val_y_file = find_file(
    "y_validation.npy"
)

test_x_file = find_file(
    "X_test.npy"
)

test_y_file = find_file(
    "y_test.npy"
)


required_files = {

    "X_train": train_x_file,

    "y_train": train_y_file,

    "X_validation": old_val_x_file,

    "y_validation": old_val_y_file,

    "X_test": test_x_file,

    "y_test": test_y_file

}


print()
print("Dataset files:")

missing = []

for name, path in required_files.items():

    if path is None:

        print(
            "MISSING:",
            name
        )

        missing.append(name)

    else:

        print(
            "OK:",
            name,
            "->",
            path
        )


if missing:

    raise FileNotFoundError(
        "Missing dataset files: "
        + str(missing)
    )


# ============================================================
# LOAD DATA
# ============================================================

print()
print("=" * 70)
print("LOADING IEEE DATA")
print("=" * 70)


X_train_full = np.load(
    train_x_file
).astype(
    np.float32
)

y_train_full = np.load(
    train_y_file
).astype(
    np.float32
)

X_old_validation = np.load(
    old_val_x_file
).astype(
    np.float32
)

y_old_validation = np.load(
    old_val_y_file
).astype(
    np.float32
)

X_test = np.load(
    test_x_file
).astype(
    np.float32
)

y_test = np.load(
    test_y_file
).astype(
    np.float32
)


print(
    "X_train:",
    X_train_full.shape
)

print(
    "y_train:",
    y_train_full.shape
)

print(
    "X_old_validation:",
    X_old_validation.shape
)

print(
    "y_old_validation:",
    y_old_validation.shape
)

print(
    "X_test:",
    X_test.shape
)

print(
    "y_test:",
    y_test.shape
)


# ============================================================
# BASIC VALIDATION
# ============================================================

print()
print("=" * 70)
print("VALIDATING DATA")
print("=" * 70)


if X_train_full.ndim != 3:

    raise ValueError(
        "X_train must be 3-dimensional."
    )


if X_old_validation.ndim != 3:

    raise ValueError(
        "X_validation must be 3-dimensional."
    )


if X_test.ndim != 3:

    raise ValueError(
        "X_test must be 3-dimensional."
    )


if X_train_full.shape[1] != WINDOW_SIZE:

    raise ValueError(
        f"Expected window size {WINDOW_SIZE}, "
        f"got {X_train_full.shape[1]}"
    )


if X_train_full.shape[2] != NUM_FEATURES:

    raise ValueError(
        f"Expected {NUM_FEATURES} features, "
        f"got {X_train_full.shape[2]}"
    )


if len(X_train_full) != len(y_train_full):

    raise ValueError(
        "X_train/y_train length mismatch."
    )


if len(X_old_validation) != len(
    y_old_validation
):

    raise ValueError(
        "Old validation X/y length mismatch."
    )


if len(X_test) != len(y_test):

    raise ValueError(
        "X_test/y_test length mismatch."
    )


print(
    "✓ Training sequences:",
    len(X_train_full)
)

print(
    "✓ Old validation sequences:",
    len(X_old_validation)
)

print(
    "✓ Test sequences:",
    len(X_test)
)

print(
    "✓ Window size:",
    WINDOW_SIZE
)

print(
    "✓ Features:",
    NUM_FEATURES
)


# ============================================================
# CHECK DATA VALUES
# ============================================================

print()
print("=" * 70)
print("CHECKING DATA VALUES")
print("=" * 70)


if not np.isfinite(
    X_train_full
).all():

    raise ValueError(
        "Training X contains NaN or Inf."
    )


if not np.isfinite(
    y_train_full
).all():

    raise ValueError(
        "Training y contains NaN or Inf."
    )


if not np.isfinite(
    X_old_validation
).all():

    raise ValueError(
        "Validation X contains NaN or Inf."
    )


if not np.isfinite(
    y_old_validation
).all():

    raise ValueError(
        "Validation y contains NaN or Inf."
    )


if not np.isfinite(
    X_test
).all():

    raise ValueError(
        "Test X contains NaN or Inf."
    )


if not np.isfinite(
    y_test
).all():

    raise ValueError(
        "Test y contains NaN or Inf."
    )


if np.any(y_train_full < 0):

    raise ValueError(
        "Training RUL contains negative values."
    )


if np.any(y_test < 0):

    raise ValueError(
        "Test RUL contains negative values."
    )


print(
    "✓ No invalid feature values"
)

print(
    "✓ No invalid RUL values"
)


# ============================================================
# RUL STATISTICS
# ============================================================

print()
print("=" * 70)
print("RUL STATISTICS")
print("=" * 70)


def print_rul_stats(
    name,
    y
):

    print(
        f"{name:<18}"
        f"Min={y.min():8.2f} "
        f"Max={y.max():8.2f} "
        f"Mean={y.mean():8.2f} "
        f"Std={y.std():8.2f}"
    )


print_rul_stats(
    "Training:",
    y_train_full
)

print_rul_stats(
    "Old validation:",
    y_old_validation
)

print_rul_stats(
    "Test:",
    y_test
)


# ============================================================
# TEMPORAL VALIDATION
# ============================================================

print()
print("=" * 70)
print("CREATING TEMPORAL VALIDATION SET")
print("=" * 70)


validation_size = int(
    len(X_train_full)
    *
    VALIDATION_FRACTION
)


if validation_size < 100:

    raise ValueError(
        "Validation set is too small."
    )


train_end = (
    len(X_train_full)
    -
    validation_size
)


X_train = X_train_full[
    :train_end
]

y_train = y_train_full[
    :train_end
]


X_validation = X_train_full[
    train_end:
]

y_validation = y_train_full[
    train_end:
]


print(
    "Original training:",
    X_train_full.shape
)

print(
    "New training:",
    X_train.shape
)

print(
    "New validation:",
    X_validation.shape
)

print(
    "Test:",
    X_test.shape
)


# ============================================================
# DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("RUL DISTRIBUTION")
print("=" * 70)


def print_distribution(
    title,
    y
):

    print()
    print(title)

    print(
        "0-20      :",
        np.sum(
            (y >= 0)
            &
            (y <= 20)
        )
    )

    print(
        "21-50     :",
        np.sum(
            (y > 20)
            &
            (y <= 50)
        )
    )

    print(
        "51-100    :",
        np.sum(
            (y > 50)
            &
            (y <= 100)
        )
    )

    print(
        "101-200   :",
        np.sum(
            (y > 100)
            &
            (y <= 200)
        )
    )

    print(
        "201+      :",
        np.sum(
            y > 200
        )
    )

    print(
        "Total     :",
        len(y)
    )

    print(
        "Min       :",
        float(y.min())
    )

    print(
        "Max       :",
        float(y.max())
    )

    print(
        "Mean      :",
        float(y.mean())
    )


print_distribution(
    "TRAIN",
    y_train
)

print_distribution(
    "VALIDATION",
    y_validation
)

print_distribution(
    "TEST",
    y_test
)


# ============================================================
# LINEAR RUL NORMALIZATION
# ============================================================

print()
print("=" * 70)
print("LINEAR RUL NORMALIZATION")
print("=" * 70)


TRAIN_RUL_MAX = float(
    np.max(y_train_full)
)


if TRAIN_RUL_MAX <= 0:

    raise ValueError(
        "Training RUL maximum must be greater than zero."
    )


# ------------------------------------------------------------
# IMPORTANT
#
# Unlike V4:
#
# V4:
# log1p(RUL) / log1p(max_RUL)
#
# V5:
# RUL / max_RUL
#
# ------------------------------------------------------------

y_train_norm = (

    y_train
    /
    TRAIN_RUL_MAX

).astype(
    np.float32
)


y_validation_norm = (

    y_validation
    /
    TRAIN_RUL_MAX

).astype(
    np.float32
)


print(
    "TRAIN_RUL_MAX:",
    TRAIN_RUL_MAX
)

print()

print(
    "Training normalized range:",
    float(y_train_norm.min()),
    "to",
    float(y_train_norm.max())
)

print(
    "Validation normalized range:",
    float(y_validation_norm.min()),
    "to",
    float(y_validation_norm.max())
)


# ============================================================
# NO RUL SAMPLE WEIGHTS
# ============================================================

print()
print("=" * 70)
print("SAMPLE WEIGHTS")
print("=" * 70)

print(
    "V5 uses uniform sample weights."
)

print(
    "No aggressive RUL weighting is applied."
)


sample_weights = np.ones(
    len(y_train_norm),
    dtype=np.float32
)


print(
    "Minimum:",
    sample_weights.min()
)

print(
    "Maximum:",
    sample_weights.max()
)

print(
    "Mean:",
    sample_weights.mean()
)


# ============================================================
# IMPORT MODEL
# ============================================================

print()
print("=" * 70)
print("IMPORTING HYBRID TRANSFORMER-BILSTM")
print("=" * 70)


if PROJECT_ROOT not in sys.path:

    sys.path.insert(
        0,
        PROJECT_ROOT
    )


SRC_DIR = os.path.join(
    PROJECT_ROOT,
    "src"
)


if SRC_DIR not in sys.path:

    sys.path.insert(
        0,
        SRC_DIR
    )


try:

    from models.hybrid_transformer_bilstm import (
        build_hybrid_model
    )

    print(
        "✓ Model imported successfully"
    )

except Exception as e:

    print(
        "ERROR importing model:"
    )

    print(e)

    raise


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 70)
print("BUILDING MODEL")
print("=" * 70)


signature = inspect.signature(
    build_hybrid_model
)


print(
    "Model function:",
    signature
)


parameters = signature.parameters


if (
    "sequence_length" in parameters
    and
    "num_features" in parameters
):

    model = build_hybrid_model(

        sequence_length=WINDOW_SIZE,

        num_features=NUM_FEATURES,

        d_model=64,

        num_heads=4,

        ff_dim=128,

        lstm_units=64,

        dropout=0.2
    )


elif "num_features" in parameters:

    model = build_hybrid_model(
        num_features=NUM_FEATURES
    )


elif "num_sensors" in parameters:

    model = build_hybrid_model(
        num_sensors=NUM_FEATURES
    )


elif "n_features" in parameters:

    model = build_hybrid_model(
        n_features=NUM_FEATURES
    )


else:

    model = build_hybrid_model()


print(
    "✓ Model created successfully"
)

print(
    "Model input:",
    model.input_shape
)

print(
    "Model output:",
    model.output_shape
)


if (
    model.input_shape[-2] != WINDOW_SIZE
    or
    model.input_shape[-1] != NUM_FEATURES
):

    raise ValueError(
        "Model input shape does not match dataset."
    )


if model.output_shape[-1] != 1:

    raise ValueError(
        "Model must have one RUL output."
    )


# ============================================================
# LOSS
# ============================================================

print()
print("=" * 70)
print("CONFIGURING LOSS")
print("=" * 70)


loss_function = tf.keras.losses.Huber(
    delta=0.10
)


# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(

    learning_rate=LEARNING_RATE,

    clipnorm=1.0
)


model.compile(

    optimizer=optimizer,

    loss=loss_function,

    metrics=[

        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        ),

        tf.keras.metrics.RootMeanSquaredError(
            name="rmse"
        )

    ]
)


print(
    "✓ Model compiled"
)


# ============================================================
# MODEL PATH
# ============================================================

model_path = os.path.join(

    MODEL_DIR,

    "hybrid_transformer_bilstm_ieee_improved_v5.keras"
)


print()
print(
    "Model will be saved to:"
)

print(
    model_path
)


# ============================================================
# NORMALIZATION FILE
# ============================================================

scale_file = os.path.join(

    OUTPUT_DIR,

    "rul_normalization.txt"
)


with open(
    scale_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"TRAIN_RUL_MAX={TRAIN_RUL_MAX}\n"
    )

    f.write(
        "Normalization=RUL/TRAIN_RUL_MAX\n"
    )

    f.write(
        "Inverse=prediction*TRAIN_RUL_MAX\n"
    )

    f.write(
        "TargetTransformation=LINEAR\n"
    )


print()
print(
    "✓ RUL normalization information saved:"
)

print(
    scale_file
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print()
print("=" * 70)
print("MODEL SUMMARY")
print("=" * 70)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=model_path,

    monitor="val_loss",

    save_best_only=True,

    mode="min",

    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=8,

    min_lr=1e-6,

    mode="min",

    verbose=1
)


early_stop = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=20,

    restore_best_weights=True,

    mode="min",

    verbose=1
)


callbacks = [

    checkpoint,

    reduce_lr,

    early_stop

]


# ============================================================
# TRAINING
# ============================================================

print()
print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)

print(
    "Training samples:",
    len(X_train)
)

print(
    "Validation samples:",
    len(X_validation)
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Epochs:",
    EPOCHS
)

print(
    "Learning rate:",
    LEARNING_RATE
)


history = model.fit(

    X_train,

    y_train_norm,

    validation_data=(

        X_validation,

        y_validation_norm

    ),

    sample_weight=sample_weights,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    shuffle=True,

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)


if not os.path.exists(model_path):

    raise FileNotFoundError(
        "Best model was not created."
    )


model = tf.keras.models.load_model(
    model_path
)


print(
    "✓ Best model loaded"
)

print(
    "Input:",
    model.input_shape
)

print(
    "Output:",
    model.output_shape
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


predicted_norm = model.predict(

    X_test,

    batch_size=BATCH_SIZE,

    verbose=1

)


predicted_norm = np.asarray(
    predicted_norm
).reshape(-1)


# ============================================================
# INVERSE NORMALIZATION
# ============================================================

predicted_rul = (

    predicted_norm
    *
    TRAIN_RUL_MAX

)


# Keep physically meaningful RUL.

predicted_rul = np.clip(

    predicted_rul,

    0.0,

    TRAIN_RUL_MAX

).astype(
    np.float32
)


# ============================================================
# TEST EVALUATION
# ============================================================

print()
print("=" * 70)
print("TEST EVALUATION")
print("=" * 70)


mae = mean_absolute_error(

    y_test,

    predicted_rul
)


rmse = np.sqrt(

    mean_squared_error(

        y_test,

        predicted_rul

    )
)


r2 = r2_score(

    y_test,

    predicted_rul
)


correlation = np.corrcoef(

    y_test,

    predicted_rul

)[0, 1]


print(
    f"MAE         : {mae:.4f}"
)

print(
    f"RMSE        : {rmse:.4f}"
)

print(
    f"R2          : {r2:.4f}"
)

print(
    f"Correlation : {correlation:.4f}"
)


# ============================================================
# PREDICTION STATISTICS
# ============================================================

print()
print("Actual RUL:")

print(
    "Min :",
    float(y_test.min())
)

print(
    "Max :",
    float(y_test.max())
)

print(
    "Mean:",
    float(y_test.mean())
)


print()
print("Predicted RUL:")

print(
    "Min :",
    float(predicted_rul.min())
)

print(
    "Max :",
    float(predicted_rul.max())
)

print(
    "Mean:",
    float(predicted_rul.mean())
)


# ============================================================
# QUANTILES
# ============================================================

print()
print("ACTUAL RUL QUANTILES")

actual_quantiles = np.quantile(

    y_test,

    [
        0.00,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        1.00
    ]

)

for q, value in zip(

    [
        0,
        10,
        25,
        50,
        75,
        90,
        100
    ],

    actual_quantiles

):

    print(
        f"{q:>3}% : {value:.2f}"
    )


print()
print("PREDICTED RUL QUANTILES")

predicted_quantiles = np.quantile(

    predicted_rul,

    [
        0.00,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        1.00
    ]

)

for q, value in zip(

    [
        0,
        10,
        25,
        50,
        75,
        90,
        100
    ],

    predicted_quantiles

):

    print(
        f"{q:>3}% : {value:.2f}"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = os.path.join(

    OUTPUT_DIR,

    "test_predictions.csv"
)


prediction_df = pd.DataFrame({

    "actual_rul":
        y_test,

    "predicted_rul":
        predicted_rul

})


prediction_df.to_csv(

    prediction_file,

    index=False
)


print()
print(
    "✓ Test predictions saved:"
)

print(
    prediction_file
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_file = os.path.join(

    OUTPUT_DIR,

    "test_metrics.txt"
)


with open(

    metrics_file,

    "w",

    encoding="utf-8"

) as f:

    f.write(
        f"MAE={mae:.6f}\n"
    )

    f.write(
        f"RMSE={rmse:.6f}\n"
    )

    f.write(
        f"R2={r2:.6f}\n"
    )

    f.write(
        f"Correlation={correlation:.6f}\n"
    )

    f.write(
        f"Actual_Min={y_test.min():.6f}\n"
    )

    f.write(
        f"Actual_Max={y_test.max():.6f}\n"
    )

    f.write(
        f"Actual_Mean={y_test.mean():.6f}\n"
    )

    f.write(
        f"Predicted_Min={predicted_rul.min():.6f}\n"
    )

    f.write(
        f"Predicted_Max={predicted_rul.max():.6f}\n"
    )

    f.write(
        f"Predicted_Mean={predicted_rul.mean():.6f}\n"
    )

    f.write(
        f"Correlation={correlation:.6f}\n"
    )

    f.write(
        f"TRAIN_RUL_MAX={TRAIN_RUL_MAX:.6f}\n"
    )

    f.write(
        "Normalization=RUL/TRAIN_RUL_MAX\n"
    )


print(
    "✓ Metrics saved:"
)

print(
    metrics_file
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


print(
    "✓ Training history saved:"
)

print(
    history_file
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print()

print(
    "Training data:",
    X_train.shape
)

print(
    "Validation data:",
    X_validation.shape
)

print(
    "Test data:",
    X_test.shape
)

print()

print(
    "Training RUL:",
    f"{y_train.min():.2f}",
    "to",
    f"{y_train.max():.2f}"
)

print(
    "Validation RUL:",
    f"{y_validation.min():.2f}",
    "to",
    f"{y_validation.max():.2f}"
)

print(
    "Test RUL:",
    f"{y_test.min():.2f}",
    "to",
    f"{y_test.max():.2f}"
)

print()

print(
    f"MAE         : {mae:.4f}"
)

print(
    f"RMSE        : {rmse:.4f}"
)

print(
    f"R2          : {r2:.4f}"
)

print(
    f"Correlation : {correlation:.4f}"
)

print()

print(
    "Model:"
)

print(
    model_path
)

print()

print(
    "Normalization:"
)

print(
    scale_file
)

print()

print(
    "Predictions:"
)

print(
    prediction_file
)

print()

print(
    "Metrics:"
)

print(
    metrics_file
)

print()

print("✓ FULL / UNCAPPED RUL")

print("✓ LINEAR RUL NORMALIZATION")

print("✓ NO AGGRESSIVE SAMPLE WEIGHTS")

print("✓ TEMPORAL VALIDATION")

print("✓ TEST BEARING REMAINS UNSEEN")

print("✓ 30-STEP SEQUENCES")

print("✓ 20 FEATURES")

print("=" * 70)