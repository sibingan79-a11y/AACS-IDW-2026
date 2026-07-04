import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, dataframe_to_arrays
from src.aacs_idw import aacs_idw_predict, standard_idw_predict
from src.metrics import error_summary


def loocv_one_time_slice(
    slice_df,
    method="aacs",
    p=2.0,
    k=5,
    T=2.0,
    high_quantile=0.80,
    lambda_scale=1.0,
    alpha_min=0.2,
    eta=0.75,
):
    """
    Run leave-one-out cross-validation for one time slice.
    """
    coords_km, values = dataframe_to_arrays(slice_df)

    preds = np.zeros(len(values), dtype=float)

    for i in range(len(values)):
        train_mask = np.ones(len(values), dtype=bool)
        train_mask[i] = False

        train_coords = coords_km[train_mask]
        train_values = values[train_mask]
        test_coord = coords_km[i:i + 1]

        if method == "standard":
            pred = standard_idw_predict(
                train_coords_km=train_coords,
                train_values=train_values,
                pred_coords_km=test_coord,
                p=p,
            )[0]

        elif method == "aacs":
            pred = aacs_idw_predict(
                train_coords_km=train_coords,
                train_values=train_values,
                pred_coords_km=test_coord,
                p=p,
                k=k,
                T=T,
                high_quantile=high_quantile,
                lambda_scale=lambda_scale,
                alpha_min=alpha_min,
                eta=eta,
            )[0]

        else:
            raise ValueError(f"Unknown method: {method}")

        preds[i] = pred

    metrics = error_summary(values, preds)

    pred_df = slice_df.copy()
    pred_df["observed"] = values
    pred_df[f"pred_{method}"] = preds
    pred_df[f"error_{method}"] = preds - values
    pred_df["method"] = method

    return metrics, pred_df


def main():
    print("=" * 60)
    print("LOOCV for Standard IDW and AACS-IDW")
    print("=" * 60)

    df = load_processed_rainfall()

    # Keep only time steps with enough stations.
    min_stations = 10

    all_metrics = []
    all_predictions = []

    times = df["time"].drop_duplicates().sort_values()

    print("Total time steps:", len(times))

    for t in times:
        slice_df = df[df["time"] == t].copy()
        slice_df = slice_df.sort_values("station_id").reset_index(drop=True)

        if len(slice_df) < min_stations:
            print(f"Skip {t}: only {len(slice_df)} stations")
            continue

        # Standard IDW
        m_std, pred_std = loocv_one_time_slice(
            slice_df=slice_df,
            method="standard",
            p=2.0,
        )

        all_metrics.append({
            "time": t,
            "method": "Standard IDW",
            **m_std,
            "n_stations": len(slice_df),
        })

        # AACS-IDW
        m_aacs, pred_aacs = loocv_one_time_slice(
            slice_df=slice_df,
            method="aacs",
            p=2.0,
            k=5,
            T=2.0,
            high_quantile=0.80,
            lambda_scale=1.0,
            alpha_min=0.2,
            eta=0.75,
        )

        all_metrics.append({
            "time": t,
            "method": "AACS-IDW",
            **m_aacs,
            "n_stations": len(slice_df),
        })

        merged = pred_std[[
            "station_id", "station_name", "lon", "lat", "time", "observed", "pred_standard", "error_standard"
        ]].merge(
            pred_aacs[[
                "station_id", "time", "pred_aacs", "error_aacs"
            ]],
            on=["station_id", "time"],
            how="left"
        )

        all_predictions.append(merged)

        print(
            f"{t} | "
            f"STD RMSE={m_std['RMSE']:.3f}, MAE={m_std['MAE']:.3f} | "
            f"AACS RMSE={m_aacs['RMSE']:.3f}, MAE={m_aacs['MAE']:.3f}"
        )

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    out_metrics = PROJECT_ROOT / "outputs" / "tables" / "loocv_metrics_by_time.csv"
    out_predictions = PROJECT_ROOT / "outputs" / "tables" / "loocv_predictions.csv"

    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(out_metrics, index=False, encoding="utf-8-sig")
    predictions_df.to_csv(out_predictions, index=False, encoding="utf-8-sig")

    print("\nSaved metrics to:")
    print(out_metrics)

    print("\nSaved predictions to:")
    print(out_predictions)

    print("\nOverall summary:")
    summary = metrics_df.groupby("method")[["RMSE", "MAE", "Bias"]].mean().reset_index()
    print(summary.to_string(index=False))

    # Save overall summary
    out_summary = PROJECT_ROOT / "outputs" / "tables" / "loocv_overall_summary.csv"
    summary.to_csv(out_summary, index=False, encoding="utf-8-sig")

    print("\nSaved overall summary to:")
    print(out_summary)

    print("\nLOOCV completed.")


if __name__ == "__main__":
    main()