from pathlib import Path
import numpy as np

# ============================================================
# PATHS
# ============================================================

SEQUENCE_DIR = Path("data/sequences/ieee")

# New files
X_OUTPUT = SEQUENCE_DIR / "X_train_rebalanced.npy"
Y_OUTPUT = SEQUENCE_DIR / "y_train_rebalanced.npy"

# ============================================================
# SETTINGS
# ============================================================

# Keep ALL degradation samples.
# Keep only 300 healthy (RUL=125) samples.
HEALTHY_SAMPLES = 300

RANDOM_SEED = 42

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CREATING REBALANCED TRAINING DATA")
    print("=" * 70)

    # --------------------------------------------------------
    # Load original training data
    # --------------------------------------------------------

    X = np.load(
        SEQUENCE_DIR / "X_train.npy"
    )

    y = np.load(
        SEQUENCE_DIR / "y_train.npy"
    )

    print("\nOriginal data:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # --------------------------------------------------------
    # Find different RUL groups
    # --------------------------------------------------------

    critical = np.where(y <= 20)[0]

    high = np.where(
        (y > 20) & (y <= 50)
    )[0]

    moderate = np.where(
        (y > 50) & (y <= 100)
    )[0]

    early = np.where(
        (y > 100) & (y < 125)
    )[0]

    healthy = np.where(
        y == 125
    )[0]

    print("\nOriginal distribution:")
    print("RUL 0-20   :", len(critical))
    print("RUL 21-50  :", len(high))
    print("RUL 51-100 :", len(moderate))
    print("RUL 101-124:", len(early))
    print("RUL 125    :", len(healthy))

    # --------------------------------------------------------
    # Select only some healthy samples
    # --------------------------------------------------------

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    if len(healthy) > HEALTHY_SAMPLES:

        selected_healthy = rng.choice(
            healthy,
            size=HEALTHY_SAMPLES,
            replace=False
        )

    else:

        selected_healthy = healthy

    # --------------------------------------------------------
    # Combine all degradation samples
    # + selected healthy samples
    # --------------------------------------------------------

    selected_indices = np.concatenate([
        critical,
        high,
        moderate,
        early,
        selected_healthy
    ])

    # Shuffle
    rng.shuffle(
        selected_indices
    )

    X_rebalanced = X[
        selected_indices
    ]

    y_rebalanced = y[
        selected_indices
    ]

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    np.save(
        X_OUTPUT,
        X_rebalanced
    )

    np.save(
        Y_OUTPUT,
        y_rebalanced
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("REBALANCED DATA RESULTS")
    print("=" * 70)

    print(
        "\nNew X shape:",
        X_rebalanced.shape
    )

    print(
        "New y shape:",
        y_rebalanced.shape
    )

    print("\nNew distribution:")

    print(
        "RUL 0-20   :",
        np.sum(y_rebalanced <= 20)
    )

    print(
        "RUL 21-50  :",
        np.sum(
            (y_rebalanced > 20)
            & (y_rebalanced <= 50)
        )
    )

    print(
        "RUL 51-100 :",
        np.sum(
            (y_rebalanced > 50)
            & (y_rebalanced <= 100)
        )
    )

    print(
        "RUL 101-124:",
        np.sum(
            (y_rebalanced > 100)
            & (y_rebalanced < 125)
        )
    )

    print(
        "RUL 125    :",
        np.sum(
            y_rebalanced == 125
        )
    )

    print("\nSaved:")

    print(X_OUTPUT)
    print(Y_OUTPUT)

    print(
        "\n✓ Rebalanced training data created successfully!"
    )


if __name__ == "__main__":
    main()