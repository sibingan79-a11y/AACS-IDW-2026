# -*- coding: utf-8 -*-
"""
Table 2: Ablation experiment for AACS-IDW

Compared methods:
1. Standard IDW
2. Radius-only IDW
   - Uses adaptive influence radius R_i
   - Uses smooth compact-support kernel K(d/R_i)
   - Does not use adaptive attenuation alpha_i

3. Attenuation-only IDW
   - Uses adaptive attenuation alpha_i
   - Does not truncate by compact-support kernel K

4. AACS-IDW
   - Uses both adaptive influence radius R_i and adaptive attenuation alpha_i

Validation:
- Leave-one-out cross-validation (LOOCV)
- Anomaly detection and adaptive parameters are recomputed within each fold
- The held-out station is never used for anomaly detection

Outputs:
- outputs/tables/table2_ablation_time_mean.csv
- outputs/tables/table2_ablation_pooled.csv
- outputs/tables/table2_ablation_per_time.csv
- outputs/tables/table2_ablation_predictions.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer


# ============================================================
# 0. Paths and parameters
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Projection used in the revised experiments
TRANSFORMER_TO_UTM = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32649",
    always_xy=True
)

# IDW exponent
P_IDW = 2.0

# Final AACS-IDW parameters
AACS_K = 5
AACS_T = 2.0
AACS_HIGH_QUANTILE = 0.80
AACS_LAMBDA_SCALE = 2.5
AACS_ALPHA_MIN = 0.6
AACS_ETA = 0.5
AACS_CORE_RATIO = 0.5

# Active rainfall threshold for optional active-event summary
ACTIVE_TIME_MAX_THRESHOLD = 5.0


# ============================================================
# 1. Basic utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    """
    Project lon/lat to EPSG:32649 and return coordinates in kilometers.
    Works for arrays.
    """
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return (
        np.asarray(x_m, dtype=float) / 1000.0,
        np.asarray(y_m, dtype=float) / 1000.0
    )


def load_processed_data(csv_path):
    """
    Load processed rainfall data and add projected coordinates.
    Required columns:
    station_id, station_name, lon, lat, time, value
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    required = {"station_id", "lon", "lat", "time", "value"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    x_km, y_km = project_lonlat_to_km(df["lon"].values, df["lat"].values)

    df["x_km"] = x_km
    df["y_km"] = y_km

    return df


def pairwise_distances(coords):
    """
    Pairwise Euclidean distance matrix in kilometers.
    """
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def robust_mad(values, eps=1e-6):
    """
    Robust local scale using MAD * 1.4826.
    """
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    scale = 1.4826 * mad
    return max(scale, eps)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true)))


def bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_pred - y_true))


# ============================================================
# 2. AACS anomaly detection and weighting
# ============================================================

def compute_aacs_parameters(
    train_df,
    k=AACS_K,
    T=AACS_T,
    high_quantile=AACS_HIGH_QUANTILE,
    lambda_scale=AACS_LAMBDA_SCALE,
    alpha_min=AACS_ALPHA_MIN,
    eta=AACS_ETA,
):
    """
    Compute activated anomalies and adaptive parameters using training stations only.

    Local anomaly score:
        S_i = max(0, (z_i - median(N_i)) / MAD(N_i))

    High-value gate:
        H = quantile(z, high_quantile)

    Activated anomaly:
        S_i > T and z_i >= H

    Adaptive parameters:
        R_i = lambda_scale * d_{i,k}
        alpha_i = alpha_min + (1 - alpha_min) * exp[-eta * max(S_i - T, 0)]
    """
    out = train_df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    vals = out["value"].to_numpy(dtype=float)
    n = len(vals)

    k_eff = min(k, n - 1)

    if k_eff < 1:
        raise ValueError("At least two training stations are required.")

    D = pairwise_distances(coords)

    local_medians = []
    local_scales = []
    scores = []
    kth_dists = []

    for i in range(n):
        dist_i = D[i].copy()
        dist_i[i] = np.inf

        nn_idx = np.argsort(dist_i)[:k_eff]
        nn_vals = vals[nn_idx]

        local_med = float(np.median(nn_vals))
        local_scale = float(robust_mad(nn_vals))

        score = max(0.0, (vals[i] - local_med) / local_scale)
        kth_dist = float(dist_i[nn_idx[-1]])

        local_medians.append(local_med)
        local_scales.append(local_scale)
        scores.append(score)
        kth_dists.append(kth_dist)

    high_gate = float(np.quantile(vals, high_quantile))

    out["local_median"] = local_medians
    out["local_scale"] = local_scales
    out["local_anomaly_score"] = scores
    out["kth_neighbor_dist_km"] = kth_dists
    out["high_gate_threshold"] = high_gate

    out["is_activated_anomaly"] = (
        (out["value"] >= high_gate)
        & (out["local_anomaly_score"] > T)
    )

    out["adaptive_R_km"] = lambda_scale * out["kth_neighbor_dist_km"]

    out["adaptive_alpha"] = alpha_min + (1.0 - alpha_min) * np.exp(
        -eta * np.maximum(out["local_anomaly_score"] - T, 0.0)
    )
    out["adaptive_alpha"] = out["adaptive_alpha"].clip(alpha_min, 1.0)

    # Non-activated stations are not constrained.
    out.loc[~out["is_activated_anomaly"], "adaptive_R_km"] = np.inf
    out.loc[~out["is_activated_anomaly"], "adaptive_alpha"] = 1.0

    return out


def smooth_compact_kernel(u, core_ratio=AACS_CORE_RATIO):
    """
    Smooth compact-support kernel K(u).

    K(u) = 1,                    0 <= u <= core_ratio
         = 1 - 3s^2 + 2s^3,      core_ratio < u < 1
         = 0,                    u >= 1

    where:
        s = (u - core_ratio) / (1 - core_ratio)
    """
    u = np.asarray(u, dtype=float)

    K = np.zeros_like(u, dtype=float)

    core_mask = (u >= 0.0) & (u <= core_ratio)
    K[core_mask] = 1.0

    decay_mask = (u > core_ratio) & (u < 1.0)

    if np.any(decay_mask):
        s = (u[decay_mask] - core_ratio) / (1.0 - core_ratio)
        K[decay_mask] = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3

    return K


def predict_one(
    x_target,
    y_target,
    train_diag_df,
    method,
    p=P_IDW,
    core_ratio=AACS_CORE_RATIO,
):
    """
    Predict one target point using a selected method.

    method:
        "standard"
        "radius_only"
        "attenuation_only"
        "aacs"
    """
    x_src = train_diag_df["x_km"].to_numpy(dtype=float)
    y_src = train_diag_df["y_km"].to_numpy(dtype=float)
    z_src = train_diag_df["value"].to_numpy(dtype=float)

    d = np.sqrt((x_src - x_target) ** 2 + (y_src - y_target) ** 2)

    # Exact interpolation at observed locations
    if np.any(d < 1e-12):
        return float(z_src[np.argmin(d)])

    base_w = 1.0 / np.power(d, p)

    if method == "standard":
        w = base_w

    else:
        activated = train_diag_df["is_activated_anomaly"].to_numpy(dtype=bool)
        R = train_diag_df["adaptive_R_km"].to_numpy(dtype=float)
        alpha = train_diag_df["adaptive_alpha"].to_numpy(dtype=float)

        w = base_w.copy()

        if np.any(activated):
            u = d / (R + 1e-12)
            u_clip = np.minimum(u, 1.0)

            K = smooth_compact_kernel(u, core_ratio=core_ratio)
            P = alpha + (1.0 - alpha) * (1.0 - u_clip) ** 2

            if method == "radius_only":
                constrained_w = base_w * K

            elif method == "attenuation_only":
                constrained_w = base_w * P

            elif method == "aacs":
                constrained_w = base_w * K * P

            else:
                raise ValueError(f"Unknown method: {method}")

            w[activated] = constrained_w[activated]

    sum_w = np.sum(w)

    if sum_w <= 1e-12:
        return float(np.mean(z_src))

    return float(np.sum(w * z_src) / sum_w)


# ============================================================
# 3. LOOCV ablation experiment
# ============================================================

METHODS = [
    {
        "key": "standard",
        "name": "Standard IDW",
    },
    {
        "key": "radius_only",
        "name": "Radius-only IDW",
    },
    {
        "key": "attenuation_only",
        "name": "Attenuation-only IDW",
    },
    {
        "key": "aacs",
        "name": "AACS-IDW",
    },
]


def run_loocv_for_time_slice(time_df):
    """
    Run LOOCV for one time slice.
    Anomaly detection is recomputed within each fold using training data only.
    """
    time_df = time_df.copy().reset_index(drop=True)

    records = []

    for holdout_idx in range(len(time_df)):
        test_row = time_df.iloc[holdout_idx]
        train_df = time_df.drop(index=holdout_idx).reset_index(drop=True)

        train_diag = compute_aacs_parameters(train_df)

        row_record = {
            "time": test_row["time"],
            "station_id": test_row["station_id"],
            "station_name": test_row["station_name"] if "station_name" in test_row else "",
            "lon": test_row["lon"],
            "lat": test_row["lat"],
            "observed": float(test_row["value"]),
        }

        x_target = float(test_row["x_km"])
        y_target = float(test_row["y_km"])

        for method in METHODS:
            pred = predict_one(
                x_target=x_target,
                y_target=y_target,
                train_diag_df=train_diag,
                method=method["key"],
                p=P_IDW,
                core_ratio=AACS_CORE_RATIO,
            )

            row_record[method["key"]] = pred

        records.append(row_record)

    return pd.DataFrame(records)


def compute_metric_table(pred_df):
    """
    Compute pooled metrics for a prediction table.
    """
    rows = []

    y_true = pred_df["observed"].to_numpy(dtype=float)

    for method in METHODS:
        key = method["key"]
        y_pred = pred_df[key].to_numpy(dtype=float)

        rows.append({
            "method": method["name"],
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "bias": bias(y_true, y_pred),
            "n": len(pred_df),
        })

    return pd.DataFrame(rows)


def compute_per_time_metrics(all_pred_df):
    """
    Compute metrics for each time slice and each method.
    """
    rows = []

    for t, g in all_pred_df.groupby("time"):
        y_true = g["observed"].to_numpy(dtype=float)

        for method in METHODS:
            key = method["key"]
            y_pred = g[key].to_numpy(dtype=float)

            rows.append({
                "time": t,
                "method": method["name"],
                "rmse": rmse(y_true, y_pred),
                "mae": mae(y_true, y_pred),
                "bias": bias(y_true, y_pred),
                "n": len(g),
                "max_observed": float(g["observed"].max()),
                "mean_observed": float(g["observed"].mean()),
            })

    return pd.DataFrame(rows)


def compute_time_mean_summary(per_time_df):
    """
    Average metrics across time slices.
    """
    summary = (
        per_time_df
        .groupby("method", as_index=False)
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            bias=("bias", "mean"),
            n_time_slices=("time", "nunique"),
            mean_max_observed=("max_observed", "mean"),
            mean_observed=("mean_observed", "mean"),
        )
    )

    return summary


def add_relative_changes(summary_df, baseline_method="Standard IDW"):
    """
    Add percentage changes relative to Standard IDW.

    Negative rmse_change_pct or mae_change_pct means improvement.
    For bias, abs_bias_change_pct is based on absolute bias.
    """
    out = summary_df.copy()

    baseline = out[out["method"] == baseline_method]

    if baseline.empty:
        return out

    base_rmse = float(baseline["rmse"].iloc[0])
    base_mae = float(baseline["mae"].iloc[0])
    base_abs_bias = abs(float(baseline["bias"].iloc[0]))

    out["rmse_change_pct"] = (out["rmse"] - base_rmse) / base_rmse * 100.0
    out["mae_change_pct"] = (out["mae"] - base_mae) / base_mae * 100.0

    if base_abs_bias > 1e-12:
        out["abs_bias_change_pct"] = (
            (out["bias"].abs() - base_abs_bias) / base_abs_bias * 100.0
        )
    else:
        out["abs_bias_change_pct"] = np.nan

    return out


# ============================================================
# 4. Main
# ============================================================

def main():
    print("=" * 72)
    print("Table 2 ablation experiment: Standard IDW vs AACS variants")
    print("=" * 72)

    df = load_processed_data(DATA_PATH)

    print(f"[INFO] Data path: {DATA_PATH}")
    print(f"[INFO] Records: {len(df)}")
    print(f"[INFO] Stations: {df['station_id'].nunique()}")
    print(f"[INFO] Time slices: {df['time'].nunique()}")
    print(f"[INFO] Max value: {df['value'].max():.3f}")

    all_predictions = []

    time_values = sorted(df["time"].unique())

    for idx, t in enumerate(time_values, start=1):
        time_df = df[df["time"] == t].copy().reset_index(drop=True)

        print(
            f"[INFO] LOOCV time slice {idx}/{len(time_values)}: "
            f"{pd.to_datetime(t)} | n={len(time_df)} | "
            f"max={time_df['value'].max():.3f}"
        )

        pred_t = run_loocv_for_time_slice(time_df)
        all_predictions.append(pred_t)

    all_pred_df = pd.concat(all_predictions, ignore_index=True)

    # --------------------------------------------------------
    # Save all predictions
    # --------------------------------------------------------
    predictions_csv = OUT_DIR / "table2_ablation_predictions.csv"
    all_pred_df.to_csv(predictions_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved LOOCV predictions: {predictions_csv}")

    # --------------------------------------------------------
    # Per-time metrics
    # --------------------------------------------------------
    per_time_df = compute_per_time_metrics(all_pred_df)

    per_time_csv = OUT_DIR / "table2_ablation_per_time.csv"
    per_time_df.to_csv(per_time_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved per-time metrics: {per_time_csv}")

    # --------------------------------------------------------
    # Time-mean summary
    # --------------------------------------------------------
    time_mean_df = compute_time_mean_summary(per_time_df)
    time_mean_df = add_relative_changes(time_mean_df)

    # Keep preferred method order
    method_order = {m["name"]: i for i, m in enumerate(METHODS)}
    time_mean_df["method_order"] = time_mean_df["method"].map(method_order)
    time_mean_df = (
        time_mean_df
        .sort_values("method_order")
        .drop(columns=["method_order"])
        .reset_index(drop=True)
    )

    time_mean_csv = OUT_DIR / "table2_ablation_time_mean.csv"
    time_mean_df.to_csv(time_mean_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved time-mean summary: {time_mean_csv}")

    # --------------------------------------------------------
    # Pooled summary
    # --------------------------------------------------------
    pooled_df = compute_metric_table(all_pred_df)
    pooled_df = add_relative_changes(pooled_df)

    pooled_df["method_order"] = pooled_df["method"].map(method_order)
    pooled_df = (
        pooled_df
        .sort_values("method_order")
        .drop(columns=["method_order"])
        .reset_index(drop=True)
    )

    pooled_csv = OUT_DIR / "table2_ablation_pooled.csv"
    pooled_df.to_csv(pooled_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved pooled summary: {pooled_csv}")

    # --------------------------------------------------------
    # Optional active-rainfall time-mean summary
    # --------------------------------------------------------
    active_times = (
        per_time_df[per_time_df["max_observed"] >= ACTIVE_TIME_MAX_THRESHOLD]["time"]
        .drop_duplicates()
    )

    active_per_time_df = per_time_df[per_time_df["time"].isin(active_times)].copy()

    if len(active_per_time_df) > 0:
        active_time_mean_df = compute_time_mean_summary(active_per_time_df)
        active_time_mean_df = add_relative_changes(active_time_mean_df)

        active_time_mean_df["method_order"] = active_time_mean_df["method"].map(method_order)
        active_time_mean_df = (
            active_time_mean_df
            .sort_values("method_order")
            .drop(columns=["method_order"])
            .reset_index(drop=True)
        )

        active_csv = OUT_DIR / "table2_ablation_active_time_mean.csv"
        active_time_mean_df.to_csv(active_csv, index=False, encoding="utf-8-sig")

        print(f"[INFO] Saved active-rainfall time-mean summary: {active_csv}")

    # --------------------------------------------------------
    # Print main tables
    # --------------------------------------------------------
    print("\n" + "=" * 72)
    print("TIME-MEAN SUMMARY")
    print("=" * 72)
    print(
        time_mean_df[
            [
                "method",
                "rmse",
                "mae",
                "bias",
                "rmse_change_pct",
                "mae_change_pct",
                "abs_bias_change_pct",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("POOLED SUMMARY")
    print("=" * 72)
    print(
        pooled_df[
            [
                "method",
                "rmse",
                "mae",
                "bias",
                "rmse_change_pct",
                "mae_change_pct",
                "abs_bias_change_pct",
            ]
        ].to_string(index=False)
    )

    print("\n[OK] Table 2 ablation experiment completed.")


if __name__ == "__main__":
    main()