# ============================================================
# IEEE PHM 2012 - REBALANCED FEATURE NORMALIZATION
# ============================================================

import os
import numpy as np

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

SEQUENCE_DIR = os.path.join(
    BASE_DIR,
    "data",
    "sequences"
)

BALANCED_DIR = os.path.join(
    SEQUENCE_DIR,
    "ieee_balanced"
)

IEEE_DIR = os.path.join(
    SEQUENCE_DIR,
    "ieee"
)

os.makedirs(BALANCED_DIR, exist_ok=True)


# ------------------------------------------------------------
# FILE PATHS
# ------------------------------------------------------------

X_TRAIN_PATH = os.path.join(
    BALANCED_DIR,
    "X_train.npy"
)

Y_TRAIN_PATH = os.path.join(
    BALANCED_DIR,
    "y_train.npy"
)

X_VALIDATION_PATH = os.path.join(
    IEEE_DIR,
    "X_validation.npy"
)

Y_VALIDATION_PATH = os.path.join(
    IEEE_DIR,
    "y_validation.npy"
)

X_TEST_PATH = os.path.join(
    IEEE_DIR,
    "X_test.npy"
)

Y_TEST_PATH = os.path.join(
    IEEE_DIR,
    "y_test.npy"
)


# ------------------------------------------------------------
# OUTPUT FILES
# ------------------------------------------------------------

X_TRAIN_NORMALIZED_PATH = os.path.join(
    BALANCED_DIR,
    "X_train_normalized.npy"
)

X_VALIDATION_NORMALIZED_PATH = os.path.join(
    BALANCED_DIR,
    "X_validation_normalized.npy"
)

X_TEST_NORMALIZED_PATH = os.path.join(
    BALANCED_DIR,
    "X_test_normalized.npy"
)

FEATURE_MEAN_PATH = os.path.join(
    BALANCED_DIR,
    "feature_mean.npy"
)

FEATURE_STD_PATH = os.path.join(
    BALANCED_DIR,
    "feature_std.npy"
)


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

print("=" * 70)
print("IEEE PHM 2012 FEATURE NORMALIZATION")
print("=" * 70)


# ------------------------------------------------------------
# LOAD TRAINING DATA
# ------------------------------------------------------------

print("\nLoading BALANCED training data...")

X_train = np.load(X_TRAIN_PATH).astype(np.float32)
y_train = np.load(Y_TRAIN_PATH).astype(np.float32)

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# ------------------------------------------------------------
# LOAD VALIDATION DATA
# ------------------------------------------------------------

print("\nLoading validation data...")

X_validation = np.load(X_VALIDATION_PATH).astype(np.float32)
y_validation = np.load(Y_VALIDATION_PATH).astype(np.float32)

print("X_validation:", X_validation.shape)
print("y_validation:", y_validation.shape)


# ------------------------------------------------------------
# LOAD TEST DATA
# ------------------------------------------------------------

print("\nLoading test data...")

X_test = np.load(X_TEST_PATH).astype(np.float32)
y_test = np.load(Y_TEST_PATH).astype(np.float32)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# ------------------------------------------------------------
# DATA CHECK
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATA CHECK")
print("=" * 70)

assert X_train.ndim == 3
assert X_validation.ndim == 3
assert X_test.ndim == 3

assert X_train.shape[1] == X_validation.shape[1]
assert X_train.shape[1] == X_test.shape[1]

assert X_train.shape[2] == X_validation.shape[2]
assert X_train.shape[2] == X_test.shape[2]

assert X_train.shape[0] == y_train.shape[0]
assert X_validation.shape[0] == y_validation.shape[0]
assert X_test.shape[0] == y_test.shape[0]

print("✓ Training:", X_train.shape)
print("✓ Validation:", X_validation.shape)
print("✓ Test:", X_test.shape)

WINDOW_SIZE = X_train.shape[1]
N_FEATURES = X_train.shape[2]

print("✓ Window size:", WINDOW_SIZE)
print("✓ Features:", N_FEATURES)


# ------------------------------------------------------------
# CALCULATE TRAINING STATISTICS
# ------------------------------------------------------------
#
# VERY IMPORTANT:
#
# Statistics are calculated ONLY from training data.
#
# Validation and test data MUST NOT be used to calculate
# mean/std.
#
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CALCULATING TRAINING STATISTICS")
print("=" * 70)

# Flatten only the sample and timestep dimensions.
# Keep the 20 features separate.

train_flat = X_train.reshape(-1, N_FEATURES)

feature_mean = np.mean(
    train_flat,
    axis=0
).astype(np.float32)

feature_std = np.std(
    train_flat,
    axis=0
).astype(np.float32)


# ------------------------------------------------------------
# SAFETY CHECK
# ------------------------------------------------------------

if np.any(feature_std < 1e-8):

    bad_features = np.where(
        feature_std < 1e-8
    )[0]

    raise ValueError(
        f"Zero/near-zero standard deviation in features: "
        f"{bad_features + 1}"
    )


# ------------------------------------------------------------
# PRINT FEATURE STATISTICS
# ------------------------------------------------------------

print("\nFeature statistics:")

for i in range(N_FEATURES):

    print(
        f"Feature {i + 1:02d}: "
        f"mean={feature_mean[i]:.6f}, "
        f"std={feature_std[i]:.6f}"
    )


# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("NORMALIZING DATA")
print("=" * 70)

print("\nUsing TRAINING statistics for:")
print("  ✓ Training")
print("  ✓ Validation")
print("  ✓ Test")


X_train_normalized = (
    X_train - feature_mean.reshape(1, 1, -1)
) / feature_std.reshape(1, 1, -1)


X_validation_normalized = (
    X_validation - feature_mean.reshape(1, 1, -1)
) / feature_std.reshape(1, 1, -1)


X_test_normalized = (
    X_test - feature_mean.reshape(1, 1, -1)
) / feature_std.reshape(1, 1, -1)


# ------------------------------------------------------------
# CHECK FOR NaN / INF
# ------------------------------------------------------------

for name, X in [
    ("TRAIN", X_train_normalized),
    ("VALIDATION", X_validation_normalized),
    ("TEST", X_test_normalized)
]:

    if not np.isfinite(X).all():

        raise ValueError(
            f"{name} contains NaN or infinite values."
        )


# ------------------------------------------------------------
# PRINT NORMALIZED STATISTICS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("NORMALIZED DATA STATISTICS")
print("=" * 70)

print("\nTRAIN:")
print("Minimum:", X_train_normalized.min())
print("Maximum:", X_train_normalized.max())
print("Mean:", X_train_normalized.mean())
print("Std:", X_train_normalized.std())

print("\nVALIDATION:")
print("Minimum:", X_validation_normalized.min())
print("Maximum:", X_validation_normalized.max())
print("Mean:", X_validation_normalized.mean())
print("Std:", X_validation_normalized.std())

print("\nTEST:")
print("Minimum:", X_test_normalized.min())
print("Maximum:", X_test_normalized.max())
print("Mean:", X_test_normalized.mean())
print("Std:", X_test_normalized.std())


# ------------------------------------------------------------
# SAVE NORMALIZED DATA
# ------------------------------------------------------------

np.save(
    X_TRAIN_NORMALIZED_PATH,
    X_train_normalized.astype(np.float32)
)

np.save(
    X_VALIDATION_NORMALIZED_PATH,
    X_validation_normalized.astype(np.float32)
)

np.save(
    X_TEST_NORMALIZED_PATH,
    X_test_normalized.astype(np.float32)
)

np.save(
    FEATURE_MEAN_PATH,
    feature_mean
)

np.save(
    FEATURE_STD_PATH,
    feature_std
)


# ------------------------------------------------------------
# VERIFY SAVED FILES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SAVED FILES")
print("=" * 70)

print("✓", X_TRAIN_NORMALIZED_PATH)
print("✓", X_VALIDATION_NORMALIZED_PATH)
print("✓", X_TEST_NORMALIZED_PATH)
print("✓", FEATURE_MEAN_PATH)
print("✓", FEATURE_STD_PATH)


# ------------------------------------------------------------
# FINAL SHAPES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL SHAPES")
print("=" * 70)

print("Training   :", X_train_normalized.shape)
print("Validation :", X_validation_normalized.shape)
print("Test       :", X_test_normalized.shape)

print("\nNormalization completed successfully.")