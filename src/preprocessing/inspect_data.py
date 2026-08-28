from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = Path("data/raw/CMAPSSData/train_FD001.txt")


# NASA CMAPSS FD001 columns
COLUMNS = [
    "unit_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
]

COLUMNS += [f"sensor_{i}" for i in range(1, 22)]


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

def load_data():
    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    return df


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    df = load_data()

    print("=" * 60)
    print("NASA CMAPSS FD001 DATASET INSPECTION")
    print("=" * 60)

    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nNumber of engines:")
    print(df["unit_id"].nunique())

    print("\nEngine IDs:")
    print(df["unit_id"].unique())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nData types:")
    print(df.dtypes)

    print("\nCycles per engine:")
    print(df.groupby("unit_id")["cycle"].max().head(10))

    print("\nBasic statistics:")
    print(df.describe())