import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, get_time_slice, dataframe_to_arrays
from src.grid import create_regular_grid
from src.aacs_idw import aacs_idw_predict, standard_idw_predict


FINAL_PARAMS = {
    "p": 2.0,
    "k": 5,
    "T": 2.0,
    "high_quantile": 0.80,
    "lambda_scale": 2.5,
    "alpha_min": 0.6,
    "eta": 0.5,
    "core_ratio": 0.5,
}

EPSG_CODE = "EPSG:32649"


def projected_km_to_lonlat(coords_km, epsg_code=EPSG_CODE):
    """
    Convert projected coordinates in kilometers back to lon/lat.
    """
    coords_km = np.asarray(coords_km, dtype=float)
    coords_m = coords_km * 1000.0

    transformer = Transformer.from_crs(
        epsg_code,
        "EPSG:4326",
        always_xy=True
    )

    lon, lat = transformer.transform(coords_m[:, 0], coords_m[:, 1])
    return np.asarray(lon), np.asarray(lat)


def main():
    print("=" * 60)
    print("Export map data for QGIS")
    print("=" * 60)

    df = load_processed_rainfall()

    # Use the representative time step with the maximum observed rainfall.
    idx_max = df["value"].idxmax()
    test_time = df.loc[idx_max, "time"]

    print("Selected time:", test_time)

    slice_df = get_time_slice(df, test_time)
    coords_km, values = dataframe_to_arrays(slice_df, epsg_code=EPSG_CODE)

    grid_resolution_km = 5.0

    grid_x, grid_y, grid_points = create_regular_grid(
        coords_km=coords_km,
        resolution_km=grid_resolution_km,
        buffer_km=20.0,
    )

    print("Grid shape:", grid_x.shape)
    print("Grid points:", len(grid_points))

    print("Running Standard IDW prediction...")
    pred_std = standard_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        p=2.0,
    )

    print("Running AACS-IDW prediction...")
    pred_aacs, diag = aacs_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        return_diagnostics=True,
        **FINAL_PARAMS,
    )

    difference = pred_std - pred_aacs

    is_anomaly = diag["is_anomaly"]
    anomaly_idx = np.where(is_anomaly)[0]

    if len(anomaly_idx) == 0:
        raise RuntimeError("No activated anomaly points detected.")

    background_threshold = float(np.mean(values[~is_anomaly]))
    high_threshold_5mm = 5.0

    print("Detected anomaly count:", len(anomaly_idx))
    print("Background threshold:", background_threshold)
    print("Fixed high threshold:", high_threshold_5mm)

    # Convert grid points to lon/lat for QGIS.
    grid_lon, grid_lat = projected_km_to_lonlat(grid_points, epsg_code=EPSG_CODE)

    grid_df = pd.DataFrame({
        "lon": grid_lon,
        "lat": grid_lat,
        "x_km": grid_points[:, 0],
        "y_km": grid_points[:, 1],
        "x_m": grid_points[:, 0] * 1000.0,
        "y_m": grid_points[:, 1] * 1000.0,
        "standard_idw": pred_std,
        "aacs_idw": pred_aacs,
        "difference_std_minus_aacs": difference,
        "high_mask_standard_background": (pred_std >= background_threshold).astype(int),
        "high_mask_aacs_background": (pred_aacs >= background_threshold).astype(int),
        "high_mask_standard_5mm": (pred_std >= high_threshold_5mm).astype(int),
        "high_mask_aacs_5mm": (pred_aacs >= high_threshold_5mm).astype(int),
    })

    # Station table
    station_df = slice_df.copy()
    station_df["x_km"] = coords_km[:, 0]
    station_df["y_km"] = coords_km[:, 1]
    station_df["x_m"] = coords_km[:, 0] * 1000.0
    station_df["y_m"] = coords_km[:, 1] * 1000.0
    station_df["observed_value"] = values
    station_df["is_anomaly"] = diag["is_anomaly"].astype(int)
    station_df["local_anomaly_score"] = diag["scores"]
    station_df["local_median"] = diag["local_median"]
    station_df["local_scale"] = diag["local_scale"]
    station_df["adaptive_R_km"] = diag["R_i"]
    station_df["adaptive_alpha"] = diag["alpha_i"]
    station_df["background_threshold"] = background_threshold

    # Replace inf for non-anomaly R_i to blank-friendly NaN.
    station_df.loc[station_df["is_anomaly"] == 0, "adaptive_R_km"] = np.nan

    anomaly_df = station_df[station_df["is_anomaly"] == 1].copy()

    # Export XYZ-style files for QGIS raster interpolation / gridding if needed.
    standard_xyz = grid_df[["x_m", "y_m", "standard_idw"]].rename(
        columns={"standard_idw": "z"}
    )
    aacs_xyz = grid_df[["x_m", "y_m", "aacs_idw"]].rename(
        columns={"aacs_idw": "z"}
    )
    difference_xyz = grid_df[["x_m", "y_m", "difference_std_minus_aacs"]].rename(
        columns={"difference_std_minus_aacs": "z"}
    )

    out_dir = PROJECT_ROOT / "outputs" / "qgis"
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_path = out_dir / "qgis_grid_predictions.csv"
    station_path = out_dir / "qgis_stations.csv"
    anomaly_path = out_dir / "qgis_anomalies.csv"

    standard_xyz_path = out_dir / "qgis_standard_idw_xyz.csv"
    aacs_xyz_path = out_dir / "qgis_aacs_idw_xyz.csv"
    difference_xyz_path = out_dir / "qgis_difference_xyz.csv"

    metadata_path = out_dir / "qgis_export_metadata.txt"

    grid_df.to_csv(grid_path, index=False, encoding="utf-8-sig")
    station_df.to_csv(station_path, index=False, encoding="utf-8-sig")
    anomaly_df.to_csv(anomaly_path, index=False, encoding="utf-8-sig")

    standard_xyz.to_csv(standard_xyz_path, index=False, encoding="utf-8-sig")
    aacs_xyz.to_csv(aacs_xyz_path, index=False, encoding="utf-8-sig")
    difference_xyz.to_csv(difference_xyz_path, index=False, encoding="utf-8-sig")

    metadata_lines = [
        "QGIS export metadata",
        "=" * 60,
        f"Selected time: {test_time}",
        f"Coordinate reference system: {EPSG_CODE}",
        f"Grid resolution: {grid_resolution_km} km",
        f"Grid points: {len(grid_df)}",
        f"Station count: {len(station_df)}",
        f"Activated anomaly count: {len(anomaly_df)}",
        f"Background threshold: {background_threshold}",
        f"Fixed high threshold: {high_threshold_5mm}",
        "",
        "Final AACS-IDW parameters:",
    ]

    for key, value in FINAL_PARAMS.items():
        metadata_lines.append(f"{key}: {value}")

    metadata_lines.extend([
        "",
        "Exported files:",
        str(grid_path.name),
        str(station_path.name),
        str(anomaly_path.name),
        str(standard_xyz_path.name),
        str(aacs_xyz_path.name),
        str(difference_xyz_path.name),
    ])

    metadata_path.write_text("\n".join(metadata_lines), encoding="utf-8")

    print("\nSaved QGIS files:")
    print(grid_path)
    print(station_path)
    print(anomaly_path)
    print(standard_xyz_path)
    print(aacs_xyz_path)
    print(difference_xyz_path)
    print(metadata_path)

    print("\nAnomaly points:")
    cols = [
        "station_id",
        "station_name",
        "lon",
        "lat",
        "observed_value",
        "local_anomaly_score",
        "adaptive_R_km",
        "adaptive_alpha",
    ]
    print(anomaly_df[cols].to_string(index=False))

    print("\nQGIS export completed.")


if __name__ == "__main__":
    main()