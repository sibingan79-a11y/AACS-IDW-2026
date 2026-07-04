import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, get_time_slice, dataframe_to_arrays
from src.aacs_idw import aacs_idw_predict, standard_idw_predict


def main():
    print("=" * 60)
    print("AACS-IDW core algorithm test")
    print("=" * 60)

    df = load_processed_rainfall()

    # Use the time step with the maximum observed rainfall.
    idx_max = df["value"].idxmax()
    test_time = df.loc[idx_max, "time"]

    print("Selected test time:", test_time)

    slice_df = get_time_slice(df, test_time)
    coords_km, values = dataframe_to_arrays(slice_df)

    print("Number of stations:", len(slice_df))
    print("Max rainfall:", values.max())
    print("Mean rainfall:", values.mean())
    print("Non-zero rainfall stations:", int(np.sum(values > 0)))


    # Predict at the observation points themselves.
    # Because exact interpolation is enforced, both methods should return observed values.
    pred_std = standard_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=coords_km,
        p=2.0,
    )

    pred_aacs, diag = aacs_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=coords_km,
        p=2.0,
        k=5,
        T=2.0,
        high_quantile=0.80,
        lambda_scale=1.5,
        alpha_min=0.2,
        eta=0.75,
        core_ratio=0.5,
        return_diagnostics=True,
    )
    print("High-value threshold H:", diag["high_value_threshold"])

    print("\nExact interpolation check:")
    print("Standard IDW max absolute error:", np.max(np.abs(pred_std - values)))
    print("AACS-IDW max absolute error:", np.max(np.abs(pred_aacs - values)))

    result = slice_df.copy()
    result["local_anomaly_score"] = diag["scores"]
    result["is_anomaly"] = diag["is_anomaly"]
    result["kth_neighbor_dist_km"] = diag["kth_dist"]
    result["adaptive_R_km"] = diag["R_i"]
    result["adaptive_alpha"] = diag["alpha_i"]
    result["local_median"] = diag["local_median"]
    result["local_scale"] = diag["local_scale"]

    anomaly_df = result[result["is_anomaly"]].copy()
    anomaly_df = anomaly_df.sort_values("local_anomaly_score", ascending=False)

    print("\nDetected local high anomalies:")
    if anomaly_df.empty:
        print("No local high anomalies detected under current parameters.")
    else:
        cols = [
            "station_id",
            "station_name",
            "lon",
            "lat",
            "value",
            "local_median",
            "local_scale",
            "local_anomaly_score",
            "kth_neighbor_dist_km",
            "adaptive_R_km",
            "adaptive_alpha",
        ]
        print(anomaly_df[cols].to_string(index=False))

    out_path = PROJECT_ROOT / "outputs" / "tables" / "aacs_core_test_anomalies.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\nDiagnostic table saved to:")
    print(out_path)

    print("\nCore algorithm test completed.")


if __name__ == "__main__":
    main()