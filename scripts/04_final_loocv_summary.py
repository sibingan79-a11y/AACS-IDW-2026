import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall
from src.validation import loocv_one_time_slice
from src.metrics import error_summary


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


def summarize_predictions(predictions_df):
    """
    Calculate pooled metrics from all LOOCV predictions.
    """
    y_true = predictions_df["observed"].to_numpy(dtype=float)

    std_metrics = error_summary(
        y_true,
        predictions_df["pred_standard"].to_numpy(dtype=float)
    )

    aacs_metrics = error_summary(
        y_true,
        predictions_df["pred_aacs"].to_numpy(dtype=float)
    )

    return pd.DataFrame([
        {"method": "Standard IDW", **std_metrics},
        {"method": "AACS-IDW", **aacs_metrics},
    ])


def main():
    print("=" * 60)
    print("Final LOOCV summary for Standard IDW and AACS-IDW")
    print("=" * 60)

    print("\nFinal AACS-IDW parameters:")
    for k, v in FINAL_PARAMS.items():
        print(f"{k}: {v}")

    df = load_processed_rainfall()
    times = df["time"].drop_duplicates().sort_values()

    all_time_metrics = []
    all_predictions = []

    for t in times:
        slice_df = df[df["time"] == t].copy()
        slice_df = slice_df.sort_values("station_id").reset_index(drop=True)

        if len(slice_df) < 10:
            continue

        max_value = float(slice_df["value"].max())
        mean_value = float(slice_df["value"].mean())
        nonzero_ratio = float((slice_df["value"] > 0).mean())

        # Standard IDW
        m_std, pred_std = loocv_one_time_slice(
            slice_df=slice_df,
            method="standard",
            p=2.0,
        )

        # AACS-IDW
        m_aacs, pred_aacs = loocv_one_time_slice(
            slice_df=slice_df,
            method="aacs",
            **FINAL_PARAMS,
        )

        all_time_metrics.append({
            "time": t,
            "method": "Standard IDW",
            **m_std,
            "n_stations": len(slice_df),
            "max_value": max_value,
            "mean_value": mean_value,
            "nonzero_ratio": nonzero_ratio,
        })

        all_time_metrics.append({
            "time": t,
            "method": "AACS-IDW",
            **m_aacs,
            "n_stations": len(slice_df),
            "max_value": max_value,
            "mean_value": mean_value,
            "nonzero_ratio": nonzero_ratio,
        })

        merged = pred_std[[
            "station_id", "station_name", "lon", "lat", "time",
            "observed", "pred_standard", "error_standard"
        ]].merge(
            pred_aacs[[
                "station_id", "time", "pred_aacs", "error_aacs"
            ]],
            on=["station_id", "time"],
            how="left"
        )

        merged["max_value_at_time"] = max_value
        merged["mean_value_at_time"] = mean_value
        merged["nonzero_ratio_at_time"] = nonzero_ratio

        all_predictions.append(merged)

        print(
            f"{t} | "
            f"STD RMSE={m_std['RMSE']:.3f}, MAE={m_std['MAE']:.3f} | "
            f"AACS RMSE={m_aacs['RMSE']:.3f}, MAE={m_aacs['MAE']:.3f}"
        )

    time_metrics_df = pd.DataFrame(all_time_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    # 1. Time-mean summary
    time_mean_summary = (
        time_metrics_df
        .groupby("method")[["RMSE", "MAE", "Bias"]]
        .mean()
        .reset_index()
    )

    # 2. Pooled summary using all station-time LOOCV predictions
    pooled_summary = summarize_predictions(predictions_df)

    # 3. Active-rainfall time summary
    # A time step is considered active if max rainfall >= 5 mm/h.
    active_times = (
        time_metrics_df[time_metrics_df["max_value"] >= 5.0]["time"]
        .drop_duplicates()
    )

    active_time_metrics = time_metrics_df[time_metrics_df["time"].isin(active_times)].copy()
    active_time_mean_summary = (
        active_time_metrics
        .groupby("method")[["RMSE", "MAE", "Bias"]]
        .mean()
        .reset_index()
    )

    active_predictions = predictions_df[predictions_df["time"].isin(active_times)].copy()
    active_pooled_summary = summarize_predictions(active_predictions)

    # 4. Nonzero observed records only
    nonzero_predictions = predictions_df[predictions_df["observed"] > 0].copy()
    nonzero_pooled_summary = summarize_predictions(nonzero_predictions)

    out_dir = PROJECT_ROOT / "outputs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    time_metrics_df.to_csv(out_dir / "final_loocv_metrics_by_time.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(out_dir / "final_loocv_predictions.csv", index=False, encoding="utf-8-sig")

    time_mean_summary.to_csv(out_dir / "final_summary_time_mean.csv", index=False, encoding="utf-8-sig")
    pooled_summary.to_csv(out_dir / "final_summary_pooled.csv", index=False, encoding="utf-8-sig")
    active_time_mean_summary.to_csv(out_dir / "final_summary_active_time_mean.csv", index=False, encoding="utf-8-sig")
    active_pooled_summary.to_csv(out_dir / "final_summary_active_pooled.csv", index=False, encoding="utf-8-sig")
    nonzero_pooled_summary.to_csv(out_dir / "final_summary_nonzero_pooled.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print("Final summaries")
    print("=" * 60)

    print("\n1. Time-mean summary:")
    print(time_mean_summary.to_string(index=False))

    print("\n2. Pooled summary, all records:")
    print(pooled_summary.to_string(index=False))

    print("\n3. Active-rainfall time-mean summary, max rainfall >= 5 mm/h:")
    print(active_time_mean_summary.to_string(index=False))

    print("\n4. Active-rainfall pooled summary, max rainfall >= 5 mm/h:")
    print(active_pooled_summary.to_string(index=False))

    print("\n5. Nonzero-observation pooled summary:")
    print(nonzero_pooled_summary.to_string(index=False))

    print("\nSaved final outputs to:")
    print(out_dir)

    print("\nFinal LOOCV summary completed.")


if __name__ == "__main__":
    main()