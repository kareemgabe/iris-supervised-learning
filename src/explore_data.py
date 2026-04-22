import os
from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
PLOT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "iris_scatter.png"
MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "outputs" / ".matplotlib"


MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CONFIG_DIR)

import matplotlib.pyplot as plt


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
    print()

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for species_name, group in df.groupby("species"):
        plt.scatter(
            group["sepal_length"],
            group["petal_length"],
            label=species_name,
        )

    plt.title("Iris Dataset Scatter Plot")
    plt.xlabel("Sepal Length")
    plt.ylabel("Petal Length")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()

    print("Scatter plot saved to:")
    print(PLOT_PATH)


if __name__ == "__main__":
    main()
