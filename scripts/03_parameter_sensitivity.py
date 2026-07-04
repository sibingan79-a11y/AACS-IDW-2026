import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall
from src.validation import loocv_one_time_slice


def main():
    print("=" * 60)
    print("AACS-IDW parameter sensitivity analysis")
    print("=" * 60)

    df = load_processed_rainfall()
    times = df["time"].drop_duplicates().sort_values()

    # First-round search grid.
    lambda_values = [0.5, 0.75, 1.0, 1.25, 1.5]
    eta_values = [0.25, 0.5, 0.75, 1.0, 1.5]

    # Fixed parameters for first-round search.
    p = 2.0
    k = 5
    T = 2.0
    high_quantile = 0.80
    alpha_min = 0.2

    records = []

    total_runs = len(lambda_values) * len(eta_values)
    run_id = 0

    for lam in lambda_values:
        for eta in eta_values:
            run_id += 1
            print(f"\n[{run_id}/{total_runs}] lambda={lam}, eta={eta}")

            time_metrics = []

            for t in times:
                slice_df = df[df["time"] == t].copy()
                slice_df = slice_df.sort_values("station_id").reset_index(drop=True)

                if len(slice_df) < 10:
                    continue

                metrics, _ = loocv_one_time_slice(
                    slice_df=slice_df,
                    method="aacs",
                    p=p,
                    k=k,
                    T=T,
                    high_quantile=high_quantile,
                    lambda_scale=lam,
                    alpha_min=alpha_min,
                    eta=eta,
                )

                time_metrics.append({
                    "time": t,
                    **metrics,
                    "n_stations": len(slice_df),
                })

            time_df = pd.DataFrame(time_metrics)

            mean_rmse = time_df["RMSE"].mean()
            mean_mae = time_df["MAE"].mean()
            mean_bias = time_df["Bias"].mean()

            records.append({
                "lambda_scale": lam,
                "eta": eta,
                "mean_RMSE": mean_rmse,
                "mean_MAE": mean_mae,
                "mean_Bias": mean_bias,
                "k": k,
                "T": T,
                "high_quantile": high_quantile,
                "alpha_min": alpha_min,
            })

            print(
                f"mean RMSE={mean_rmse:.4f}, "
                f"mean MAE={mean_mae:.4f}, "
                f"mean Bias={mean_bias:.4f}"
            )

    result_df = pd.DataFrame(records)

    out_path = PROJECT_ROOT / "outputs" / "tables" / "aacs_parameter_sensitivity.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\nSaved parameter sensitivity table to:")
    print(out_path)

    print("\nTop 10 by mean_RMSE:")
    print(
        result_df.sort_values("mean_RMSE")
        .head(10)
        .to_string(index=False)
    )

    print("\nTop 10 by mean_MAE:")
    print(
        result_df.sort_values("mean_MAE")
        .head(10)
        .to_string(index=False)
    )

    # A simple combined ranking.
    # Lower RMSE and lower MAE are better.
    result_df["rank_RMSE"] = result_df["mean_RMSE"].rank(method="min")
    result_df["rank_MAE"] = result_df["mean_MAE"].rank(method="min")
    result_df["combined_rank"] = result_df["rank_RMSE"] + result_df["rank_MAE"]

    print("\nTop 10 by combined rank:")
    print(
        result_df.sort_values("combined_rank")
        .head(10)
        .to_string(index=False)
    )

    out_ranked = PROJECT_ROOT / "outputs" / "tables" / "aacs_parameter_sensitivity_ranked.csv"
    result_df.sort_values("combined_rank").to_csv(out_ranked, index=False, encoding="utf-8-sig")

    print("\nSaved ranked parameter table to:")
    print(out_ranked)

    print("\nParameter sensitivity analysis completed.")


if __name__ == "__main__":
    main()