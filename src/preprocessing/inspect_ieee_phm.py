from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# IEEE PHM 2012 DATASET INSPECTION
# ============================================================

DATASET_ROOT = Path(
    r"C:\Users\HARSHITHA\Downloads\ALL PROJECTS"
    r"\\ieee-phm-2012-data-challenge-dataset-master"
    r"\Learning_set"
)

BEARINGS = [
    "Bearing1_1",
    "Bearing1_2",
    "Bearing2_1",
    "Bearing2_2",
    "Bearing3_1",
    "Bearing3_2",
]


def inspect_file(file_path):
    """Inspect one raw acceleration CSV."""

    df = pd.read_csv(
        file_path,
        header=None
    )

    print("\n" + "=" * 70)
    print("FILE INSPECTION")
    print("=" * 70)

    print("File:", file_path.name)
    print("Shape:", df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nBasic statistics:")
    print(df.describe())

    print("\nNumber of unique values:")
    print(df.nunique())

    return df


def inspect_bearing(bearing_name):
    """Inspect one complete bearing directory."""

    bearing_path = DATASET_ROOT / bearing_name

    files = sorted(bearing_path.glob("*.csv"))

    print("\n" + "=" * 70)
    print(f"BEARING: {bearing_name}")
    print("=" * 70)

    print("Directory:", bearing_path)
    print("Number of CSV files:", len(files))

    if not files:
        print("No CSV files found!")
        return

    print("\nFirst file:", files[0].name)
    print("Last file:", files[-1].name)

    # Inspect first file
    df = inspect_file(files[0])

    # File size
    total_size = sum(f.stat().st_size for f in files)

    print("\nTotal bearing size:")
    print(f"{total_size / (1024 ** 2):.2f} MB")

    # Samples per file
    print("\nSamples in first file:", len(df))


def main():

    print("=" * 70)
    print("IEEE PHM 2012 DATASET INSPECTION")
    print("=" * 70)

    print("\nDataset root:")
    print(DATASET_ROOT)

    if not DATASET_ROOT.exists():
        print("\nERROR: Dataset directory not found!")
        return

    # Dataset summary
    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    total_files = 0
    total_size = 0

    for bearing in BEARINGS:

        bearing_path = DATASET_ROOT / bearing

        files = list(bearing_path.glob("*.csv"))

        bearing_size = sum(
            f.stat().st_size for f in files
        )

        total_files += len(files)
        total_size += bearing_size

        print(
            f"{bearing:12s} | "
            f"{len(files):5d} files | "
            f"{bearing_size / (1024 ** 2):8.2f} MB"
        )

    print("-" * 70)

    print(
        f"{'TOTAL':12s} | "
        f"{total_files:5d} files | "
        f"{total_size / (1024 ** 2):8.2f} MB"
    )

    # Inspect every bearing
    for bearing in BEARINGS:
        inspect_bearing(bearing)


if __name__ == "__main__":
    main()