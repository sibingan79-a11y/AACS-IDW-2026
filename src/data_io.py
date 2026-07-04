from pathlib import Path

import pandas as pd

from .distance import lonlat_to_projected_km


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_processed_rainfall():
    """
    Load standardized rainfall dataset.

    Returns
    -------
    df : pandas.DataFrame
        Columns include:
        station_id, station_name, lon, lat, time, value
    """
    data_path = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Processed data file not found: {data_path}")

    df = pd.read_csv(data_path)
    df["time"] = pd.to_datetime(df["time"])

    required_columns = {"station_id", "lon", "lat", "time", "value"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Current columns are: {list(df.columns)}"
        )

    return df


def get_time_slice(df, time_value):
    """
    Extract data for a single time step.

    Parameters
    ----------
    df : pandas.DataFrame
    time_value : str or pandas.Timestamp

    Returns
    -------
    slice_df : pandas.DataFrame
    """
    time_value = pd.to_datetime(time_value)

    slice_df = df[df["time"] == time_value].copy()

    if slice_df.empty:
        available_times = df["time"].drop_duplicates().sort_values()
        raise ValueError(
            f"No data found for time: {time_value}\n"
            f"Available time range: {available_times.iloc[0]} to {available_times.iloc[-1]}"
        )

    slice_df = slice_df.sort_values("station_id").reset_index(drop=True)

    return slice_df


def dataframe_to_arrays(df, epsg_code="EPSG:32649"):
    """
    Convert a rainfall dataframe to coordinate and value arrays.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain lon, lat, value.
    epsg_code : str
        Projected coordinate system.

    Returns
    -------
    coords_km : ndarray, shape (n, 2)
        Projected coordinates in kilometers.
    values : ndarray, shape (n,)
        Rainfall values.
    """
    coords_km = lonlat_to_projected_km(
        lon=df["lon"].to_numpy(),
        lat=df["lat"].to_numpy(),
        epsg_code=epsg_code
    )

    values = df["value"].to_numpy(dtype=float)

    return coords_km, values