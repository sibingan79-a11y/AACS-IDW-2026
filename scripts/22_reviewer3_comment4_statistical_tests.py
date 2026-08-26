# -*- coding: utf-8 -*-
"""
Reviewer 3 - Comment 4
Paired statistical tests and 95% confidence intervals for:
1) Rainfall validation across all time slices
2) Meuse zinc sparse-sampling validation across 100 paired repeats

Primary reporting strategy
--------------------------
- Paired unit:
    rainfall -> time slice
    Meuse    -> repeat
- Difference definition:
    AACS-IDW - Standard IDW
  Thus, for RMSE/MAE/component/leakage metrics, a negative difference favors AACS-IDW.
- Two paired tests are reported:
    paired t-test
    Wilcoxon signed-rank test
- 95% CI for the mean paired difference:
    paired bootstrap (20,000 resamples; fixed random seed)
- For lower-is-better metrics, the script also reports the reduction based on
  the ratio of paired-sample means:
    (mean(Standard) - mean(AACS)) / mean(Standard) * 100%
  and a paired-bootstrap 95% CI for that reduction.

Inputs
------
outputs/tables/final_loocv_metrics_by_time.csv
outputs/tables/case3_meuse_zinc_sparse_validation_replicates.csv

Outputs
-------
outputs/tables/reviewer3_comment4_statistical_tests.csv
outputs/tables/reviewer3_comment4_rainfall_paired_differences.csv
outputs/tables/reviewer3_comment4_meuse_paired_differences.csv
outputs/tables/reviewer3_comment4_accuracy_summary.csv

Run from repository root
------------------------
python scripts/22_reviewer3_comment4_statistical_tests.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 0. Paths and settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

RAINFALL_CSV = TABLE_DIR / "final_loocv_metrics_by_time.csv"
MEUSE_CSV = TABLE_DIR / "case3_meuse_zinc_sparse_validation_replicates.csv"

OUT_TESTS = TABLE_DIR / "reviewer3_comment4_statistical_tests.csv"
OUT_RAIN_DIFF = TABLE_DIR / "reviewer3_comment4_rainfall_paired_differences.csv"
OUT_MEUSE_DIFF = TABLE_DIR / "reviewer3_comment4_meuse_paired_differences.csv"
OUT_ACCURACY = TABLE_DIR / "reviewer3_comment4_accuracy_summary.csv"

STANDARD_NAME = "Standard IDW"
AACS_NAME = "AACS-IDW"

N_BOOT = 20000
RNG_SEED = 20260826


# ============================================================
# 1. Utilities
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")


def bootstrap_mean_diff_ci(std, aacs, n_boot=N_BOOT, seed=RNG_SEED):
    """
    Paired bootstrap 95% CI for mean(AACS - Standard).
    """
    std = np.asarray(std, dtype=float)
    aacs = np.asarray(aacs, dtype=float)

    if len(std) != len(aacs):
        raise ValueError("Paired arrays must have equal length.")

    n = len(std)
    rng = np.random.default_rng(seed)

    # sample paired row indices
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diff = (aacs[idx] - std[idx]).mean(axis=1)

    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_reduction_ci(std, aacs, n_boot=N_BOOT, seed=RNG_SEED):
    """
    Paired bootstrap 95% CI for reduction based on ratio of means:
        (mean(Standard) - mean(AACS)) / mean(Standard) * 100
    """
    std = np.asarray(std, dtype=float)
    aacs = np.asarray(aacs, dtype=float)

    if len(std) != len(aacs):
        raise ValueError("Paired arrays must have equal length.")

    n = len(std)
    rng = np.random.default_rng(seed)

    idx = rng.integers(0, n, size=(n_boot, n))
    std_mean = std[idx].mean(axis=1)
    aacs_mean = aacs[idx].mean(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        reduction = (std_mean - aacs_mean) / std_mean * 100.0

    reduction = reduction[np.isfinite(reduction)]

    if len(reduction) == 0:
        return np.nan, np.nan

    lo, hi = np.percentile(reduction, [2.5, 97.5])
    return float(lo), float(hi)


def paired_tests(dataset, metric, std, aacs, lower_is_better=True, seed_offset=0):
    """
    Compute paired statistics for one metric.
    """
    std = np.asarray(std, dtype=float)
    aacs = np.asarray(aacs, dtype=float)

    valid = np.isfinite(std) & np.isfinite(aacs)
    std = std[valid]
    aacs = aacs[valid]

    if len(std) < 2:
        raise ValueError(f"Not enough valid paired values for {dataset} / {metric}")

    diff = aacs - std

    # Paired t-test
    t_res = stats.ttest_rel(aacs, std, nan_policy="omit")

    # Wilcoxon signed-rank test.
    # If every paired difference is exactly zero, scipy cannot perform
    # the usual test; report p=1 in that degenerate case.
    if np.all(np.isclose(diff, 0.0, atol=1e-15, rtol=0.0)):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        try:
            w_res = stats.wilcoxon(
                aacs,
                std,
                alternative="two-sided",
                zero_method="wilcox",
                correction=False,
                method="auto",
            )
            wilcoxon_stat = float(w_res.statistic)
            wilcoxon_p = float(w_res.pvalue)
        except ValueError:
            wilcoxon_stat = np.nan
            wilcoxon_p = np.nan

    # Normality of paired differences is diagnostic only.
    # Shapiro is not used to cherry-pick which significance test to report.
    if 3 <= len(diff) <= 5000 and not np.allclose(diff, diff[0]):
        shapiro = stats.shapiro(diff)
        shapiro_w = float(shapiro.statistic)
        shapiro_p = float(shapiro.pvalue)
    else:
        shapiro_w = np.nan
        shapiro_p = np.nan

    # Paired bootstrap CI of the mean difference.
    ci_lo, ci_hi = bootstrap_mean_diff_ci(
        std,
        aacs,
        seed=RNG_SEED + seed_offset
    )

    std_mean = float(np.mean(std))
    aacs_mean = float(np.mean(aacs))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))

    # Cohen's dz for paired data (diagnostic / optional reporting)
    if sd_diff > 0:
        cohen_dz = mean_diff / sd_diff
    else:
        cohen_dz = np.nan

    if lower_is_better and abs(std_mean) > 1e-15:
        reduction_pct = (std_mean - aacs_mean) / std_mean * 100.0
        red_lo, red_hi = bootstrap_reduction_ci(
            std,
            aacs,
            seed=RNG_SEED + 1000 + seed_offset
        )
    else:
        reduction_pct = np.nan
        red_lo = np.nan
        red_hi = np.nan

    return {
        "dataset": dataset,
        "metric": metric,
        "n_pairs": int(len(diff)),
        "standard_mean": std_mean,
        "aacs_mean": aacs_mean,
        "mean_diff_aacs_minus_standard": mean_diff,
        "sd_paired_difference": sd_diff,
        "bootstrap95_diff_low": ci_lo,
        "bootstrap95_diff_high": ci_hi,
        "paired_t_statistic": float(t_res.statistic),
        "paired_t_p": float(t_res.pvalue),
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "shapiro_W_diff": shapiro_w,
        "shapiro_p_diff": shapiro_p,
        "cohen_dz": cohen_dz,
        "mean_reduction_pct": reduction_pct,
        "bootstrap95_reduction_pct_low": red_lo,
        "bootstrap95_reduction_pct_high": red_hi,
    }


# ============================================================
# 2. Rainfall pairing
# ============================================================

def load_rainfall_pairs():
    require_file(RAINFALL_CSV)

    df = pd.read_csv(RAINFALL_CSV)
    df["time"] = pd.to_datetime(df["time"])

    needed = {"time", "method", "RMSE", "MAE", "Bias"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Rainfall CSV missing columns: {missing}")

    # Ensure exactly one row per time x method for the two methods.
    sub = df[df["method"].isin([STANDARD_NAME, AACS_NAME])].copy()

    if sub.duplicated(["time", "method"]).any():
        dup = sub[sub.duplicated(["time", "method"], keep=False)]
        raise ValueError(
            "Duplicate rainfall rows found for time/method:\n"
            + dup[["time", "method"]].to_string(index=False)
        )

    pairs = (
        sub.pivot(index="time", columns="method", values=["RMSE", "MAE", "Bias"])
        .sort_index()
    )

    # Require both methods for every retained time slice.
    valid = np.ones(len(pairs), dtype=bool)
    for metric in ["RMSE", "MAE", "Bias"]:
        valid &= pairs[(metric, STANDARD_NAME)].notna().to_numpy()
        valid &= pairs[(metric, AACS_NAME)].notna().to_numpy()

    pairs = pairs.loc[valid].copy()

    out = pd.DataFrame({"time": pairs.index})

    for metric in ["RMSE", "MAE", "Bias"]:
        std = pairs[(metric, STANDARD_NAME)].to_numpy(dtype=float)
        aacs = pairs[(metric, AACS_NAME)].to_numpy(dtype=float)

        out[f"{metric}_standard"] = std
        out[f"{metric}_aacs"] = aacs
        out[f"{metric}_diff_aacs_minus_standard"] = aacs - std

    return out.reset_index(drop=True)


# ============================================================
# 3. Meuse pairing
# ============================================================

def load_meuse_pairs():
    require_file(MEUSE_CSV)

    df = pd.read_csv(MEUSE_CSV)

    needed = {
        "repeat_id", "method", "rmse", "mae", "bias",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
    }
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Meuse CSV missing columns: {missing}")

    sub = df[df["method"].isin([STANDARD_NAME, AACS_NAME])].copy()

    if sub.duplicated(["repeat_id", "method"]).any():
        dup = sub[sub.duplicated(["repeat_id", "method"], keep=False)]
        raise ValueError(
            "Duplicate Meuse rows found for repeat/method:\n"
            + dup[["repeat_id", "method"]].to_string(index=False)
        )

    metrics = [
        "rmse",
        "mae",
        "bias",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
    ]

    pairs = (
        sub.pivot(index="repeat_id", columns="method", values=metrics)
        .sort_index()
    )

    out = pd.DataFrame({"repeat_id": pairs.index})

    for metric in metrics:
        std = pairs[(metric, STANDARD_NAME)].to_numpy(dtype=float)
        aacs = pairs[(metric, AACS_NAME)].to_numpy(dtype=float)

        out[f"{metric}_standard"] = std
        out[f"{metric}_aacs"] = aacs
        out[f"{metric}_diff_aacs_minus_standard"] = aacs - std

    return out.reset_index(drop=True)


# ============================================================
# 4. Main
# ============================================================

def main():
    print("=" * 100)
    print("Reviewer 3 - Comment 4: paired statistical tests and confidence intervals")
    print("=" * 100)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    rainfall = load_rainfall_pairs()
    meuse = load_meuse_pairs()

    rainfall.to_csv(OUT_RAIN_DIFF, index=False, encoding="utf-8-sig")
    meuse.to_csv(OUT_MEUSE_DIFF, index=False, encoding="utf-8-sig")

    print(f"[INFO] Rainfall paired time slices: {len(rainfall)}")
    print(f"[INFO] Meuse paired repeats       : {len(meuse)}")

    results = []
    seed_i = 0

    # Rainfall: accuracy metrics across all paired time slices
    for metric in ["RMSE", "MAE", "Bias"]:
        results.append(
            paired_tests(
                dataset="Rainfall",
                metric=metric,
                std=rainfall[f"{metric}_standard"].to_numpy(),
                aacs=rainfall[f"{metric}_aacs"].to_numpy(),
                lower_is_better=(metric in ["RMSE", "MAE"]),
                seed_offset=seed_i,
            )
        )
        seed_i += 1

    # Meuse: accuracy + morphology across 100 paired repeats
    meuse_metric_info = [
        ("rmse", "RMSE", True),
        ("mae", "MAE", True),
        ("bias", "Bias", False),
        ("component_area_km2", "Component area", True),
        ("far_field_leakage_area_km2", "Far-field leakage area", True),
        ("leakage_ratio", "Leakage ratio", True),
        ("peak_preservation_ratio", "Peak-preservation ratio", False),
    ]

    for col, label, lower_is_better in meuse_metric_info:
        results.append(
            paired_tests(
                dataset="Meuse",
                metric=label,
                std=meuse[f"{col}_standard"].to_numpy(),
                aacs=meuse[f"{col}_aacs"].to_numpy(),
                lower_is_better=lower_is_better,
                seed_offset=seed_i,
            )
        )
        seed_i += 1

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUT_TESTS, index=False, encoding="utf-8-sig")

    # Reviewer-facing compact accuracy-only table
    accuracy_df = result_df[
        result_df["metric"].isin(["RMSE", "MAE", "Bias"])
    ].copy()
    accuracy_df.to_csv(OUT_ACCURACY, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------
    show_cols = [
        "dataset",
        "metric",
        "n_pairs",
        "standard_mean",
        "aacs_mean",
        "mean_diff_aacs_minus_standard",
        "bootstrap95_diff_low",
        "bootstrap95_diff_high",
        "paired_t_p",
        "wilcoxon_p",
        "mean_reduction_pct",
        "bootstrap95_reduction_pct_low",
        "bootstrap95_reduction_pct_high",
    ]

    print("\n" + "=" * 100)
    print("ACCURACY RESULTS")
    print("=" * 100)
    print(
        accuracy_df[show_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    meuse_morph = result_df[
        (result_df["dataset"] == "Meuse")
        & (~result_df["metric"].isin(["RMSE", "MAE", "Bias"]))
    ]

    print("\n" + "=" * 100)
    print("MEUSE MORPHOLOGY RESULTS")
    print("=" * 100)
    print(
        meuse_morph[show_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    print("\n" + "=" * 100)
    print("[OK] Statistical analysis completed.")
    print(f"[OK] Full tests       : {OUT_TESTS}")
    print(f"[OK] Rainfall pairs   : {OUT_RAIN_DIFF}")
    print(f"[OK] Meuse pairs      : {OUT_MEUSE_DIFF}")
    print(f"[OK] Accuracy summary : {OUT_ACCURACY}")
    print("=" * 100)


if __name__ == "__main__":
    main()
