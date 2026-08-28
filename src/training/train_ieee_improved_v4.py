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
    "ieee_improved_v4"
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

EPOCHS = 100

BATCH_SIZE = 32

LEARNING_RATE = 5e-5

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
# HEADER
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 - IMPROVED V4")
print("HYBRID TRANSFORMER-BILSTM")
print("FULL / UNCAPPED RUL")
print("LOG-NORMALIZED RUL")
print("TEMPORAL VALIDATION")
print("=" * 70)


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
    "X_validation:",
    X_old_validation.shape
)

print(
    "y_validation:",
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


if len(X_test) != len(y_test):

    raise ValueError(
        "X_test/y_test length mismatch."
    )


print(
    "✓ Training sequences:",
    len(X_train_full)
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
        f"{name:<15}"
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
# TEMPORAL VALIDATION SPLIT
# ============================================================
#
# The original validation bearing (Bearing3_1) has only
# 0-485 RUL.
#
# Therefore we use the last 20% of the TRAINING sequences
# as validation.
#
# This gives validation data containing the same large-RUL
# range represented in training.
#
# Test remains completely untouched.
#
# ============================================================

print()
print("=" * 70)
print("CREATING TEMPORAL VALIDATION SET")
print("=" * 70)


validation_size = int(
    len(X_train_full)
    * VALIDATION_FRACTION
)


if validation_size < 100:

    raise ValueError(
        "Validation set is too small."
    )


train_end = (
    len(X_train_full)
    - validation_size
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
# VALIDATION DISTRIBUTION
# ============================================================

print()
print("=" * 70)
print("VALIDATION RUL DISTRIBUTION")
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
# RUL NORMALIZATION
# ============================================================
#
# FULL RUL IS PRESERVED.
#
# The neural network predicts:
#
# log1p(RUL) / log1p(TRAIN_RUL_MAX)
#
# Then prediction is converted back using:
#
# expm1(prediction * LOG_RUL_MAX)
#
# ============================================================

print()
print("=" * 70)
print("LOG RUL NORMALIZATION")
print("=" * 70)


TRAIN_RUL_MAX = float(
    np.max(y_train)
)


if TRAIN_RUL_MAX <= 0:

    raise ValueError(
        "Training RUL maximum must be greater than zero."
    )


LOG_RUL_MAX = np.log1p(
    TRAIN_RUL_MAX
)


y_train_norm = (

    np.log1p(
        y_train
    )
    /
    LOG_RUL_MAX

).astype(
    np.float32
)


y_validation_norm = (

    np.log1p(
        y_validation
    )
    /
    LOG_RUL_MAX

).astype(
    np.float32
)


print(
    "TRAIN_RUL_MAX:",
    TRAIN_RUL_MAX
)

print(
    "LOG_RUL_MAX:",
    LOG_RUL_MAX
)

print()
print("Training normalized range:")

print(
    y_train_norm.min(),
    "to",
    y_train_norm.max()
)

print()
print("Validation normalized range:")

print(
    y_validation_norm.min(),
    "to",
    y_validation_norm.max()
)


# ============================================================
# SAMPLE WEIGHTS
# ============================================================

print()
print("=" * 70)
print("SAMPLE WEIGHTS")
print("=" * 70)


def create_sample_weights(
    y
):

    weights = np.ones(
        len(y),
        dtype=np.float32
    )

    weights[
        y <= 20
    ] = 4.0

    weights[
        (y > 20)
        &
        (y <= 50)
    ] = 3.0

    weights[
        (y > 50)
        &
        (y <= 100)
    ] = 2.0

    weights[
        (y > 100)
        &
        (y <= 200)
    ] = 1.25

    weights[
        y > 200
    ] = 1.0

    return weights


sample_weights = create_sample_weights(
    y_train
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


# ============================================================
# COMPILE MODEL
# ============================================================

print()
print("=" * 70)
print("COMPILING MODEL")
print("=" * 70)


loss_function = tf.keras.losses.Huber(
    delta=0.05
)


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

    "hybrid_transformer_bilstm_ieee_improved_v4.keras"

)


print()
print(
    "Model will be saved to:"
)

print(
    model_path
)


# ============================================================
# SAVE NORMALIZATION INFORMATION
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
        f"LOG_RUL_MAX={LOG_RUL_MAX}\n"
    )

    f.write(
        "Normalization=log1p(RUL)/log1p(TRAIN_RUL_MAX)\n"
    )

    f.write(
        "Inverse=expm1(prediction*LOG_RUL_MAX)\n"
    )


print(
    "✓ RUL normalization information saved"
)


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
# MODEL SUMMARY
# ============================================================

print()
print("=" * 70)
print("MODEL SUMMARY")
print("=" * 70)


model.summary()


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
    "Test samples:",
    len(X_test)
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


try:

    best_model = tf.keras.models.load_model(

        model_path,

        custom_objects={

            "PositionalEncoding":
                __import__(
                    "models.hybrid_transformer_bilstm",
                    fromlist=[
                        "PositionalEncoding"
                    ]
                ).PositionalEncoding,

            "TransformerEncoder":
                __import__(
                    "models.hybrid_transformer_bilstm",
                    fromlist=[
                        "TransformerEncoder"
                    ]
                ).TransformerEncoder,

            "AttentionPooling":
                __import__(
                    "models.hybrid_transformer_bilstm",
                    fromlist=[
                        "AttentionPooling"
                    ]
                ).AttentionPooling

        }

    )

except Exception as e:

    print(
        "Could not reload model."
    )

    print(
        e
    )

    print(
        "Using current model instead."
    )

    best_model = model


print(
    "✓ Best model loaded"
)

print(
    "Input:",
    best_model.input_shape
)

print(
    "Output:",
    best_model.output_shape
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)


test_predictions_norm = best_model.predict(

    X_test,

    verbose=1

).reshape(-1)


# ============================================================
# INVERSE LOG TRANSFORMATION
# ============================================================

test_predictions = np.expm1(

    test_predictions_norm
    *
    LOG_RUL_MAX

)


# Never allow negative RUL.

test_predictions = np.clip(

    test_predictions,

    0.0,

    None

)


# ============================================================
# TEST EVALUATION
# ============================================================

mae = mean_absolute_error(

    y_test,

    test_predictions

)


rmse = np.sqrt(

    mean_squared_error(

        y_test,

        test_predictions

    )

)


r2 = r2_score(

    y_test,

    test_predictions

)


print()
print("=" * 70)
print("TEST EVALUATION")
print("=" * 70)


print(
    f"MAE  : {mae:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"R2   : {r2:.4f}"
)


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
    float(test_predictions.min())
)

print(
    "Max :",
    float(test_predictions.max())
)

print(
    "Mean:",
    float(test_predictions.mean())
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

prediction_file = os.path.join(

    OUTPUT_DIR,

    "test_predictions.csv"

)


prediction_df = pd.DataFrame({

    "actual_rul":
        y_test,

    "predicted_rul":
        test_predictions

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
        f"Actual_RUL_Min={y_test.min()}\n"
    )

    f.write(
        f"Actual_RUL_Max={y_test.max()}\n"
    )

    f.write(
        f"Predicted_RUL_Min={test_predictions.min()}\n"
    )

    f.write(
        f"Predicted_RUL_Max={test_predictions.max()}\n"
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
    f"MAE : {mae:.4f}"
)

print(
    f"RMSE: {rmse:.4f}"
)

print(
    f"R2  : {r2:.4f}"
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
print("✓ LOG-NORMALIZED TRAINING")
print("✓ TRAINING SAMPLE WEIGHTS")
print("✓ TEMPORAL VALIDATION")
print("✓ TEST BEARING REMAINS UNSEEN")
print("✓ 30-STEP SEQUENCES")
print("✓ 20 FEATURES")


print("=" * 70)