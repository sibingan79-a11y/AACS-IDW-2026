import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall
from src.validation import loocv_one_time_slice


def main():
    print("=" * 60)
    print("AACS-IDW second-round parameter sensitivity")
    print("Search: lambda_scale x alpha_min")
    print("=" * 60)

    df = load_processed_rainfall()
    times = df["time"].drop_duplicates().sort_values()

    lambda_values = [1.5, 2.0, 2.5, 3.0]
    alpha_min_values = [0.2, 0.3, 0.4, 0.5, 0.6]

    # Fixed parameters
    p = 2.0
    k = 5
    T = 2.0
    high_quantile = 0.80
    eta = 0.5

    records = []

    total_runs = len(lambda_values) * len(alpha_min_values)
    run_id = 0

    for lam in lambda_values:
        for alpha_min in alpha_min_values:
            run_id += 1
            print(f"\n[{run_id}/{total_runs}] lambda={lam}, alpha_min={alpha_min}")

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
                "alpha_min": alpha_min,
                "mean_RMSE": mean_rmse,
                "mean_MAE": mean_mae,
                "mean_Bias": mean_bias,
                "k": k,
                "T": T,
                "high_quantile": high_quantile,
                "eta": eta,
            })

            print(
                f"mean RMSE={mean_rmse:.4f}, "
                f"mean MAE={mean_mae:.4f}, "
                f"mean Bias={mean_bias:.4f}"
            )

    result_df = pd.DataFrame(records)

    result_df["rank_RMSE"] = result_df["mean_RMSE"].rank(method="min")
    result_df["rank_MAE"] = result_df["mean_MAE"].rank(method="min")
    result_df["rank_abs_Bias"] = result_df["mean_Bias"].abs().rank(method="min")
    result_df["combined_rank"] = (
        result_df["rank_RMSE"]
        + result_df["rank_MAE"]
        + result_df["rank_abs_Bias"]
    )

    out_path = PROJECT_ROOT / "outputs" / "tables" / "aacs_parameter_sensitivity_alpha.csv"
    out_ranked = PROJECT_ROOT / "outputs" / "tables" / "aacs_parameter_sensitivity_alpha_ranked.csv"

    out_path.parent.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    result_df.sort_values("combined_rank").to_csv(out_ranked, index=False, encoding="utf-8-sig")

    print("\nSaved second-round parameter sensitivity table to:")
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

    print("\nTop 10 by absolute Bias:")
    print(
        result_df.assign(abs_Bias=result_df["mean_Bias"].abs())
        .sort_values("abs_Bias")
        .head(10)
        .to_string(index=False)
    )

    print("\nTop 10 by combined rank:")
    print(
        result_df.sort_values("combined_rank")
        .head(10)
        .to_string(index=False)
    )

    print("\nSecond-round parameter sensitivity completed.")


if __name__ == "__main__":
    main()