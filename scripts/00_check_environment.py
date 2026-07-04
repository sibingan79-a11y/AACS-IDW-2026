import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import matplotlib
import sklearn
import pyproj


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"


def main():
    print("=" * 60)
    print("AACS-IDW environment check")
    print("=" * 60)

    print(f"Python version: {sys.version}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    print(f"SciPy version: {scipy.__version__}")
    print(f"Matplotlib version: {matplotlib.__version__}")
    print(f"Scikit-learn version: {sklearn.__version__}")
    print(f"PyProj version: {pyproj.__version__}")

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nChecking data file:")
    print(DATA_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}\n"
            "Please put your CSV file at data/processed/rainfall_ragasa_processed.csv"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"station_id", "lon", "lat", "time", "value"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Current columns are: {list(df.columns)}"
        )

    print("\nData preview:")
    print(df.head())

    print("\nData summary:")
    print(df[["lon", "lat", "value"]].describe())

    print("\nMissing values:")
    print(df[["station_id", "lon", "lat", "time", "value"]].isna().sum())

    print("\nNumber of records:", len(df))
    print("Number of stations:", df["station_id"].nunique())
    print("Number of time steps:", df["time"].nunique())

    print("\nCheck passed.")


if __name__ == "__main__":
    main()