from pathlib import Path
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_DIR = Path("data/sequences/ieee")

OUTPUT_DIR = Path(
    "data/sequences/ieee_balanced"
)

RANDOM_SEED = 42


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("=" * 70)
print("IEEE PHM 2012 TRAINING SEQUENCE BALANCING")
print("=" * 70)

X_train = np.load(
    SEQUENCE_DIR / "X_train.npy"
)

y_train = np.load(
    SEQUENCE_DIR / "y_train.npy"
)

print("\nOriginal training data:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)


# ============================================================
# CREATE RUL GROUPS
# ============================================================

group_0_20 = np.where(
    y_train <= 20
)[0]

group_21_50 = np.where(
    (y_train > 20) &
    (y_train <= 50)
)[0]

group_51_100 = np.where(
    (y_train > 50) &
    (y_train <= 100)
)[0]

group_101_124 = np.where(
    (y_train > 100) &
    (y_train < 125)
)[0]

group_125 = np.where(
    y_train == 125
)[0]


print("\nOriginal distribution:")

print(
    "RUL 0-20:",
    len(group_0_20)
)

print(
    "RUL 21-50:",
    len(group_21_50)
)

print(
    "RUL 51-100:",
    len(group_51_100)
)

print(
    "RUL 101-124:",
    len(group_101_124)
)

print(
    "RUL 125:",
    len(group_125)
)


# ============================================================
# TARGET SAMPLE SIZE
# ============================================================

# We do NOT need to make every group exactly equal.
# We increase the representation of degradation samples
# while keeping the dataset size reasonable.

TARGET_PER_GROUP = 500

rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# BALANCED SAMPLING FUNCTION
# ============================================================

def sample_group(
    indices,
    target_size
):

    if len(indices) == 0:
        return np.array(
            [],
            dtype=np.int64
        )

    # Oversampling with replacement
    selected = rng.choice(
        indices,
        size=target_size,
        replace=True
    )

    return selected


# ============================================================
# SAMPLE EACH GROUP
# ============================================================

balanced_0_20 = sample_group(
    group_0_20,
    TARGET_PER_GROUP
)

balanced_21_50 = sample_group(
    group_21_50,
    TARGET_PER_GROUP
)

balanced_51_100 = sample_group(
    group_51_100,
    TARGET_PER_GROUP
)

balanced_101_124 = sample_group(
    group_101_124,
    TARGET_PER_GROUP
)

balanced_125 = sample_group(
    group_125,
    TARGET_PER_GROUP
)


# ============================================================
# COMBINE
# ============================================================

balanced_indices = np.concatenate(
    [
        balanced_0_20,
        balanced_21_50,
        balanced_51_100,
        balanced_101_124,
        balanced_125
    ]
)


# Shuffle
rng.shuffle(
    balanced_indices
)


X_balanced = X_train[
    balanced_indices
]

y_balanced = y_train[
    balanced_indices
]


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

np.save(
    OUTPUT_DIR / "X_train.npy",
    X_balanced
)

np.save(
    OUTPUT_DIR / "y_train.npy",
    y_balanced
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BALANCED TRAINING DATA")
print("=" * 70)

print(
    "\nX_train:",
    X_balanced.shape
)

print(
    "y_train:",
    y_balanced.shape
)

print(
    "\nRUL distribution:"
)

print(
    "RUL 0-20:",
    np.sum(y_balanced <= 20)
)

print(
    "RUL 21-50:",
    np.sum(
        (y_balanced > 20) &
        (y_balanced <= 50)
    )
)

print(
    "RUL 51-100:",
    np.sum(
        (y_balanced > 50) &
        (y_balanced <= 100)
    )
)

print(
    "RUL 101-124:",
    np.sum(
        (y_balanced > 100) &
        (y_balanced < 125)
    )
)

print(
    "RUL 125:",
    np.sum(
        y_balanced == 125
    )
)

print(
    "\nSaved to:"
)

print(
    OUTPUT_DIR / "X_train.npy"
)

print(
    OUTPUT_DIR / "y_train.npy"
)

print(
    "\nBalancing completed successfully!"
)