import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, get_time_slice, dataframe_to_arrays
from src.distance import pairwise_distance_matrix


def main():
    print("=" * 60)
    print("Projected coordinate check")
    print("=" * 60)

    df = load_processed_rainfall()

    print("Loaded records:", len(df))
    print("Stations:", df["station_id"].nunique())
    print("Time steps:", df["time"].nunique())

    # Use the first available time step for coordinate checking
    first_time = df["time"].drop_duplicates().sort_values().iloc[0]
    slice_df = get_time_slice(df, first_time)

    coords_km, values = dataframe_to_arrays(slice_df)

    print("\nSelected time step:", first_time)
    print("Number of stations in this time step:", len(slice_df))

    print("\nProjected coordinates preview, unit = km:")
    for i in range(min(5, len(slice_df))):
        print(
            slice_df.loc[i, "station_id"],
            slice_df.loc[i, "station_name"],
            "x_km =", round(coords_km[i, 0], 3),
            "y_km =", round(coords_km[i, 1], 3),
            "value =", values[i]
        )

    dist_mat = pairwise_distance_matrix(coords_km)

    # Ignore diagonal zeros
    nonzero_dist = dist_mat[dist_mat > 0]

    print("\nDistance summary, unit = km:")
    print("min distance:", round(float(np.min(nonzero_dist)), 3))
    print("mean distance:", round(float(np.mean(nonzero_dist)), 3))
    print("max distance:", round(float(np.max(nonzero_dist)), 3))

    print("\nCheck passed.")


if __name__ == "__main__":
    main()