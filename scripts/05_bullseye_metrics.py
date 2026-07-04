import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, get_time_slice, dataframe_to_arrays
from src.grid import create_regular_grid
from src.aacs_idw import aacs_idw_predict, standard_idw_predict
from src.morphology import compute_bullseye_metrics_for_anomaly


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


def main():
    print("=" * 60)
    print("Bull's-eye morphology metrics")
    print("=" * 60)

    df = load_processed_rainfall()

    # Use the time step with the maximum observed rainfall.
    idx_max = df["value"].idxmax()
    test_time = df.loc[idx_max, "time"]

    print("Selected time:", test_time)

    slice_df = get_time_slice(df, test_time)
    coords_km, values = dataframe_to_arrays(slice_df)

    print("Number of stations:", len(slice_df))
    print("Max observed value:", float(values.max()))
    print("Mean observed value:", float(values.mean()))

    grid_resolution_km = 5.0

    grid_x, grid_y, grid_points = create_regular_grid(
        coords_km=coords_km,
        resolution_km=grid_resolution_km,
        buffer_km=20.0,
    )

    print("Grid shape:", grid_x.shape)
    print("Grid points:", len(grid_points))

    pred_std = standard_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        p=2.0,
    ).reshape(grid_x.shape)

    pred_aacs, diag = aacs_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        return_diagnostics=True,
        **FINAL_PARAMS,
    )

    pred_aacs = pred_aacs.reshape(grid_x.shape)

    is_anomaly = diag["is_anomaly"]
    anomaly_indices = np.where(is_anomaly)[0]

    if len(anomaly_indices) == 0:
        raise RuntimeError("No anomaly points detected for the selected time step.")

    # Background threshold: mean value of non-anomalous stations.
    background_threshold = float(np.mean(values[~is_anomaly]))

    print("Detected anomaly count:", len(anomaly_indices))
    print("Background threshold:", background_threshold)

    records = []

    for idx in anomaly_indices:
        station_id = slice_df.loc[idx, "station_id"]
        station_name = slice_df.loc[idx, "station_name"]
        anomaly_xy = coords_km[idx]
        anomaly_value = float(values[idx])
        reference_radius = float(diag["R_i"][idx])

        for method, pred_grid in [
            ("Standard IDW", pred_std),
            ("AACS-IDW", pred_aacs),
        ]:
            metrics = compute_bullseye_metrics_for_anomaly(
                prediction_grid=pred_grid,
                grid_x=grid_x,
                grid_y=grid_y,
                anomaly_xy=anomaly_xy,
                anomaly_value=anomaly_value,
                reference_radius_km=reference_radius,
                background_threshold=background_threshold,
                grid_resolution_km=grid_resolution_km,
                peak_search_radius_km=10.0,
            )

            records.append({
                "time": test_time,
                "method": method,
                "station_id": station_id,
                "station_name": station_name,
                "observed_value": anomaly_value,
                "anomaly_score": float(diag["scores"][idx]),
                "adaptive_R_km": reference_radius,
                "adaptive_alpha": float(diag["alpha_i"][idx]),
                "background_threshold": background_threshold,
                **metrics,
            })

    metrics_df = pd.DataFrame(records)

    out_dir = PROJECT_ROOT / "outputs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "bullseye_metrics_representative_time.csv"
    metrics_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\nBull's-eye metrics by anomaly:")
    print(metrics_df.to_string(index=False))

    summary = (
        metrics_df
        .groupby("method")[
            [
                "dominant_radius_km",
                "component_area_km2",
                "far_field_leakage_area_km2",
                "leakage_ratio",
                "peak_preservation_ratio",
            ]
        ]
        .mean()
        .reset_index()
    )

    summary_path = out_dir / "bullseye_metrics_summary_representative_time.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\nSummary by method:")
    print(summary.to_string(index=False))

    print("\nSaved outputs:")
    print(out_path)
    print(summary_path)

    print("\nBull's-eye morphology metrics completed.")


if __name__ == "__main__":
    main()