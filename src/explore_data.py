from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris.csv"


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("First 5 rows:")
    print(df.head())
    print()

    print("Dataset shape:")
    print(df.shape)
    print()

    print("Column names:")
    print(df.columns.tolist())
    print()

    print("Class counts:")
    print(df["species"].value_counts())
    print()

    print("Summary statistics:")
    print(df.describe())


if __name__ == "__main__":
    main()
