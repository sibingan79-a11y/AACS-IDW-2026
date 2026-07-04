from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "rainfall_ragasa.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"


def main():
    print("=" * 60)
    print("Preparing rainfall data")
    print("=" * 60)

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)

    print("Original columns:")
    print(list(df.columns))

    required_raw_columns = {
        "station_id",
        "lat",
        "lon",
        "Year",
        "Month",
        "Day",
        "Hour",
        "Precipitation (mm)",
    }

    missing = required_raw_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required raw columns: {missing}\n"
            f"Current columns are: {list(df.columns)}"
        )

    # Build standard time column
    df["time"] = pd.to_datetime(
        dict(
            year=df["Year"],
            month=df["Month"],
            day=df["Day"],
            hour=df["Hour"],
        ),
        errors="coerce",
    )

    # Rename precipitation column to value
    df["value"] = pd.to_numeric(df["Precipitation (mm)"], errors="coerce")

    # Keep optional station name if available
    if "Station" in df.columns:
        station_name_col = df["Station"]
    else:
        station_name_col = pd.NA

    out = pd.DataFrame(
        {
            "station_id": df["station_id"],
            "station_name": station_name_col,
            "lon": pd.to_numeric(df["lon"], errors="coerce"),
            "lat": pd.to_numeric(df["lat"], errors="coerce"),
            "time": df["time"],
            "value": df["value"],
        }
    )

    # Basic cleaning
    before = len(out)
    out = out.dropna(subset=["station_id", "lon", "lat", "time", "value"])
    after = len(out)

    # Sort for reproducibility
    out = out.sort_values(["time", "station_id"]).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\nOriginal records: {before}")
    print(f"Valid records after cleaning: {after}")
    print(f"Dropped records: {before - after}")

    print("\nProcessed data preview:")
    print(out.head())

    print("\nNumber of stations:", out["station_id"].nunique())
    print("Number of time steps:", out["time"].nunique())
    print("Time range:", out["time"].min(), "to", out["time"].max())

    print("\nValue summary:")
    print(out["value"].describe())

    print(f"\nProcessed file saved to:\n{OUT_PATH}")
    print("\nData preparation completed.")


if __name__ == "__main__":
    main()