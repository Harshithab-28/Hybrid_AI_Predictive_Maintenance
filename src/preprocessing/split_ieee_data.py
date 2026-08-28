from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_PATH = Path(
    "data/processed/ieee_features.csv"
)

OUTPUT_DIR = Path(
    "data/processed/ieee"
)

# --------------------------------------------------
# Bearing split
# --------------------------------------------------

TRAIN_BEARINGS = [
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2"
]

VALIDATION_BEARINGS = [
    "Bearing3_1"
]

TEST_BEARINGS = [
    "Bearing3_2"
]


def main():

    print("=" * 70)
    print("IEEE PHM 2012 DATA SPLIT")
    print("=" * 70)

    # --------------------------------------------------
    # Load feature dataset
    # --------------------------------------------------

    df = pd.read_csv(INPUT_PATH)

    print(f"\nTotal rows: {len(df)}")
    print(
        f"Total bearings: "
        f"{df['bearing'].nunique()}"
    )

    print("\nAvailable bearings:")
    print(df["bearing"].unique())

    # --------------------------------------------------
    # Create splits
    # --------------------------------------------------

    train_df = df[
        df["bearing"].isin(TRAIN_BEARINGS)
    ].copy()

    validation_df = df[
        df["bearing"].isin(VALIDATION_BEARINGS)
    ].copy()

    test_df = df[
        df["bearing"].isin(TEST_BEARINGS)
    ].copy()

    # --------------------------------------------------
    # Create output directory
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    train_path = (
        OUTPUT_DIR / "train.csv"
    )

    validation_path = (
        OUTPUT_DIR / "validation.csv"
    )

    test_path = (
        OUTPUT_DIR / "test.csv"
    )

    train_df.to_csv(
        train_path,
        index=False
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    test_df.to_csv(
        test_path,
        index=False
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SPLIT RESULTS")
    print("=" * 70)

    print(
        f"\nTraining rows: "
        f"{len(train_df)}"
    )

    print(
        f"Validation rows: "
        f"{len(validation_df)}"
    )

    print(
        f"Test rows: "
        f"{len(test_df)}"
    )

    print("\nTraining bearings:")
    print(
        train_df["bearing"]
        .unique()
    )

    print("\nValidation bearings:")
    print(
        validation_df["bearing"]
        .unique()
    )

    print("\nTest bearings:")
    print(
        test_df["bearing"]
        .unique()
    )

    print("\nSaved files:")
    print(train_path)
    print(validation_path)
    print(test_path)

    print(
        "\nData splitting completed successfully!"
    )


if __name__ == "__main__":
    main()