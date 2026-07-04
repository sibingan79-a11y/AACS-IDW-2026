# -*- coding: utf-8 -*-
"""
Batch multi-time morphology validation for the Ragasa rainfall event.

Selected time slices:
    2025-09-24 14:00:00
    2025-09-24 16:00:00
    2025-09-24 18:00:00
    2025-09-24 20:00:00

Purpose:
- Evaluate the temporal robustness of AACS-IDW within the same rainfall event.
- Compare Standard IDW and AACS-IDW across representative high-activity
  rainfall time slices.

Compared methods:
1. Standard IDW
2. AACS-IDW

Outputs:
- outputs/tables/table4_multitime_rainfall_validation_extended.csv
- outputs/tables/table4_multitime_rainfall_validation_extended_rounded.csv
- outputs/tables/table4_multitime_activated_anomalies.csv
"""

from pathlib import Path
from collections import deque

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

SELECTED_TIMES = [
    "2025-09-24 14:00:00",
    "2025-09-24 16:00:00",
    "2025-09-24 18:00:00",
    "2025-09-24 20:00:00",
]

# Projection: Guangdong / South China area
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

# Morphology grid settings
GRID_RESOLUTION_KM = 5.0
GRID_BUFFER_KM = 20.0


# ============================================================
# 1. Basic utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return (
        np.asarray(x_m, dtype=float) / 1000.0,
        np.asarray(y_m, dtype=float) / 1000.0
    )


def load_processed_data(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    x_km, y_km = project_lonlat_to_km(
        df["lon"].values,
        df["lat"].values
    )

    df["x_km"] = x_km
    df["y_km"] = y_km

    return df


def get_time_slice(df, selected_time):
    t = pd.to_datetime(selected_time)
    sub = df[df["time"] == t].copy()

    if sub.empty:
        raise ValueError(f"No records found for selected time: {selected_time}")

    sub = sub.sort_values("station_id").reset_index(drop=True)
    return sub


def pairwise_distances(coords):
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def robust_mad(values, eps=1e-6):
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return max(1.4826 * mad, eps)


# ============================================================
# 2. AACS anomaly detection and prediction
# ============================================================

def compute_aacs_parameters(df):
    out = df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    vals = out["value"].to_numpy(dtype=float)
    n = len(vals)

    k_eff = min(AACS_K, n - 1)

    if k_eff < 1:
        raise ValueError("At least two stations are required.")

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

    high_gate = float(np.quantile(vals, AACS_HIGH_QUANTILE))

    out["local_median"] = local_medians
    out["local_scale"] = local_scales
    out["local_anomaly_score"] = scores
    out["kth_neighbor_dist_km"] = kth_dists
    out["high_gate_threshold"] = high_gate

    out["is_activated_anomaly"] = (
        (out["value"] >= high_gate)
        & (out["local_anomaly_score"] > AACS_T)
    )

    out["adaptive_R_km"] = AACS_LAMBDA_SCALE * out["kth_neighbor_dist_km"]

    out["adaptive_alpha"] = AACS_ALPHA_MIN + (1.0 - AACS_ALPHA_MIN) * np.exp(
        -AACS_ETA * np.maximum(out["local_anomaly_score"] - AACS_T, 0.0)
    )

    out["adaptive_alpha"] = out["adaptive_alpha"].clip(AACS_ALPHA_MIN, 1.0)

    out.loc[~out["is_activated_anomaly"], "adaptive_R_km"] = np.inf
    out.loc[~out["is_activated_anomaly"], "adaptive_alpha"] = 1.0

    return out


def smooth_compact_kernel(u):
    u = np.asarray(u, dtype=float)

    K = np.zeros_like(u, dtype=float)

    core_mask = (u >= 0.0) & (u <= AACS_CORE_RATIO)
    K[core_mask] = 1.0

    decay_mask = (u > AACS_CORE_RATIO) & (u < 1.0)

    if np.any(decay_mask):
        s = (u[decay_mask] - AACS_CORE_RATIO) / (1.0 - AACS_CORE_RATIO)
        K[decay_mask] = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3

    return K


def predict_grid(method, grid_x, grid_y, diag_df):
    """
    method:
        standard
        aacs
    """
    x_src = diag_df["x_km"].to_numpy(dtype=float)
    y_src = diag_df["y_km"].to_numpy(dtype=float)
    z_src = diag_df["value"].to_numpy(dtype=float)

    activated = diag_df["is_activated_anomaly"].to_numpy(dtype=bool)
    R = diag_df["adaptive_R_km"].to_numpy(dtype=float)
    alpha = diag_df["adaptive_alpha"].to_numpy(dtype=float)

    gx = grid_x.ravel()
    gy = grid_y.ravel()

    pred = np.zeros_like(gx, dtype=float)

    for idx, (xq, yq) in enumerate(zip(gx, gy)):
        d = np.sqrt((x_src - xq) ** 2 + (y_src - yq) ** 2)

        if np.any(d < 1e-12):
            pred[idx] = float(z_src[np.argmin(d)])
            continue

        base_w = 1.0 / np.power(d, P_IDW)

        if method == "standard":
            w = base_w

        elif method == "aacs":
            w = base_w.copy()

            if np.any(activated):
                u = d / (R + 1e-12)
                u_clip = np.minimum(u, 1.0)

                K = smooth_compact_kernel(u)
                P = alpha + (1.0 - alpha) * (1.0 - u_clip) ** 2

                constrained_w = base_w * K * P
                w[activated] = constrained_w[activated]

        else:
            raise ValueError(f"Unknown method: {method}")

        sum_w = np.sum(w)

        if sum_w <= 1e-12:
            pred[idx] = float(np.mean(z_src))
        else:
            pred[idx] = float(np.sum(w * z_src) / sum_w)

    return pred.reshape(grid_x.shape)


# ============================================================
# 3. Grid and morphology functions
# ============================================================

def create_regular_grid(df):
    x_min = float(df["x_km"].min()) - GRID_BUFFER_KM
    x_max = float(df["x_km"].max()) + GRID_BUFFER_KM
    y_min = float(df["y_km"].min()) - GRID_BUFFER_KM
    y_max = float(df["y_km"].max()) + GRID_BUFFER_KM

    x_values = np.arange(x_min, x_max + GRID_RESOLUTION_KM, GRID_RESOLUTION_KM)
    y_values = np.arange(y_min, y_max + GRID_RESOLUTION_KM, GRID_RESOLUTION_KM)

    grid_x, grid_y = np.meshgrid(x_values, y_values)

    return grid_x, grid_y


def nearest_grid_cell(x, y, grid_x, grid_y):
    dist2 = (grid_x - x) ** 2 + (grid_y - y) ** 2
    flat_idx = int(np.argmin(dist2))
    return np.unravel_index(flat_idx, grid_x.shape)


def get_neighbors(r, c, n_rows, n_cols):
    offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1)
    ]

    for dr, dc in offsets:
        rr = r + dr
        cc = c + dc

        if 0 <= rr < n_rows and 0 <= cc < n_cols:
            yield rr, cc


def connected_component_from_seed(high_mask, seed_rc):
    n_rows, n_cols = high_mask.shape
    seed_r, seed_c = seed_rc

    component = np.zeros_like(high_mask, dtype=bool)

    if not high_mask[seed_r, seed_c]:
        return component

    q = deque()
    q.append((seed_r, seed_c))
    component[seed_r, seed_c] = True

    while q:
        r, c = q.popleft()

        for rr, cc in get_neighbors(r, c, n_rows, n_cols):
            if high_mask[rr, cc] and not component[rr, cc]:
                component[rr, cc] = True
                q.append((rr, cc))

    return component


def build_anomaly_component_mask(high_mask, grid_x, grid_y, activated_df):
    selected_mask = np.zeros_like(high_mask, dtype=bool)
    skipped_count = 0

    for _, row in activated_df.iterrows():
        seed_rc = nearest_grid_cell(
            float(row["x_km"]),
            float(row["y_km"]),
            grid_x,
            grid_y
        )

        comp = connected_component_from_seed(high_mask, seed_rc)

        if np.any(comp):
            selected_mask = selected_mask | comp
        else:
            skipped_count += 1

    return selected_mask, skipped_count


def compute_peak_preservation(pred_grid, grid_x, grid_y, activated_df):
    ratios = []

    for _, row in activated_df.iterrows():
        r, c = nearest_grid_cell(
            float(row["x_km"]),
            float(row["y_km"]),
            grid_x,
            grid_y
        )

        pred_val = float(pred_grid[r, c])
        obs_val = float(row["value"])

        if obs_val > 0:
            ratios.append(pred_val / obs_val)

    if not ratios:
        return np.nan

    return float(np.mean(ratios))


def compute_morphology_metrics(method_name, pred_grid, grid_x, grid_y,
                               activated_df, background_threshold):
    high_mask = pred_grid >= background_threshold

    selected_mask, skipped_count = build_anomaly_component_mask(
        high_mask=high_mask,
        grid_x=grid_x,
        grid_y=grid_y,
        activated_df=activated_df
    )

    cell_area_km2 = GRID_RESOLUTION_KM ** 2

    component_cell_count = int(np.sum(selected_mask))
    component_area_km2 = component_cell_count * cell_area_km2

    peak_preservation_ratio = compute_peak_preservation(
        pred_grid,
        grid_x,
        grid_y,
        activated_df
    )

    if component_cell_count == 0:
        return {
            "method": method_name,
            "component_area_km2": 0.0,
            "far_field_leakage_area_km2": 0.0,
            "leakage_ratio": np.nan,
            "peak_preservation_ratio": peak_preservation_ratio,
            "component_cell_count": 0,
            "skipped_anomaly_seeds": skipped_count,
        }

    selected_x = grid_x[selected_mask]
    selected_y = grid_y[selected_mask]

    anomaly_x = activated_df["x_km"].to_numpy(dtype=float)
    anomaly_y = activated_df["y_km"].to_numpy(dtype=float)
    anomaly_R = activated_df["adaptive_R_km"].to_numpy(dtype=float)

    dx = selected_x[:, None] - anomaly_x[None, :]
    dy = selected_y[:, None] - anomaly_y[None, :]

    D = np.sqrt(dx ** 2 + dy ** 2)

    nearest_idx = np.argmin(D, axis=1)
    nearest_dist = D[np.arange(D.shape[0]), nearest_idx]
    nearest_R = anomaly_R[nearest_idx]

    far_field_mask = nearest_dist > nearest_R
    far_field_area_km2 = int(np.sum(far_field_mask)) * cell_area_km2

    leakage_ratio = (
        far_field_area_km2 / component_area_km2
        if component_area_km2 > 0
        else np.nan
    )

    return {
        "method": method_name,
        "component_area_km2": component_area_km2,
        "far_field_leakage_area_km2": far_field_area_km2,
        "leakage_ratio": leakage_ratio,
        "peak_preservation_ratio": peak_preservation_ratio,
        "component_cell_count": component_cell_count,
        "skipped_anomaly_seeds": skipped_count,
    }


# ============================================================
# 4. Batch workflow
# ============================================================

METHODS = [
    ("standard", "Standard IDW"),
    ("aacs", "AACS-IDW"),
]


def add_reduction_columns(metrics_df):
    """
    Add positive reduction percentages for AACS-IDW relative to Standard IDW
    within each selected time slice.
    """
    out = metrics_df.copy()

    out["component_area_reduction_pct"] = np.nan
    out["far_field_leakage_area_reduction_pct"] = np.nan
    out["leakage_ratio_reduction_pct"] = np.nan
    out["peak_preservation_change_pct"] = np.nan

    for selected_time, g in out.groupby("time"):
        std = g[g["method"] == "Standard IDW"]
        aacs = g[g["method"] == "AACS-IDW"]

        if std.empty or aacs.empty:
            continue

        std_idx = std.index[0]
        aacs_idx = aacs.index[0]

        std_area = float(out.loc[std_idx, "component_area_km2"])
        std_leak_area = float(out.loc[std_idx, "far_field_leakage_area_km2"])
        std_ratio = float(out.loc[std_idx, "leakage_ratio"])
        std_peak = float(out.loc[std_idx, "peak_preservation_ratio"])

        aacs_area = float(out.loc[aacs_idx, "component_area_km2"])
        aacs_leak_area = float(out.loc[aacs_idx, "far_field_leakage_area_km2"])
        aacs_ratio = float(out.loc[aacs_idx, "leakage_ratio"])
        aacs_peak = float(out.loc[aacs_idx, "peak_preservation_ratio"])

        if abs(std_area) > 1e-12:
            out.loc[aacs_idx, "component_area_reduction_pct"] = (
                (std_area - aacs_area) / std_area * 100.0
            )

        if abs(std_leak_area) > 1e-12:
            out.loc[aacs_idx, "far_field_leakage_area_reduction_pct"] = (
                (std_leak_area - aacs_leak_area) / std_leak_area * 100.0
            )

        if abs(std_ratio) > 1e-12:
            out.loc[aacs_idx, "leakage_ratio_reduction_pct"] = (
                (std_ratio - aacs_ratio) / std_ratio * 100.0
            )

        if abs(std_peak) > 1e-12:
            out.loc[aacs_idx, "peak_preservation_change_pct"] = (
                (aacs_peak - std_peak) / std_peak * 100.0
            )

    return out


def round_output(df):
    rounded_df = df.copy()

    round_3_cols = [
        "max_rainfall",
        "mean_rainfall",
        "high_gate_H",
        "background_threshold",
        "component_area_km2",
        "far_field_leakage_area_km2",
    ]

    round_4_cols = [
        "leakage_ratio",
        "peak_preservation_ratio",
    ]

    round_2_cols = [
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
        "peak_preservation_change_pct",
    ]

    for col in round_3_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(3)

    for col in round_4_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(4)

    for col in round_2_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(2)

    return rounded_df


def main():
    print("=" * 90)
    print("Batch multi-time morphology validation")
    print("=" * 90)

    df_all = load_processed_data(DATA_PATH)

    print(f"[INFO] Data path: {DATA_PATH}")
    print(f"[INFO] Records: {len(df_all)}")
    print(f"[INFO] Stations: {df_all['station_id'].nunique()}")
    print(f"[INFO] Time slices: {df_all['time'].nunique()}")
    print(f"[INFO] Selected times: {len(SELECTED_TIMES)}")

    all_metric_rows = []
    all_anomaly_rows = []

    for selected_time in SELECTED_TIMES:
        print("\n" + "-" * 90)
        print(f"[INFO] Processing time slice: {selected_time}")
        print("-" * 90)

        df = get_time_slice(df_all, selected_time)

        print(f"[INFO] Station count: {len(df)}")
        print(f"[INFO] Max rainfall: {df['value'].max():.3f} mm/h")
        print(f"[INFO] Mean rainfall: {df['value'].mean():.3f} mm/h")
        print(f"[INFO] Nonzero count: {(df['value'] > 0).sum()}")

        diag = compute_aacs_parameters(df)

        activated_df = diag[diag["is_activated_anomaly"]].copy().reset_index(drop=True)

        if activated_df.empty:
            print("[WARN] No activated anomalies detected. This time slice will be skipped.")
            continue

        high_gate = float(diag["high_gate_threshold"].iloc[0])

        background_threshold = float(
            diag.loc[~diag["is_activated_anomaly"], "value"].mean()
        )

        print(f"[INFO] High-value gate H: {high_gate:.3f} mm/h")
        print(f"[INFO] Background threshold: {background_threshold:.3f} mm/h")
        print(f"[INFO] Activated anomaly count: {len(activated_df)}")

        activated_names = []
        activated_values = []

        print("[INFO] Activated anomalies:")
        for _, row in activated_df.iterrows():
            station_name = row["station_name"] if "station_name" in row else ""
            activated_names.append(str(station_name))
            activated_values.append(f"{float(row['value']):.2f}")

            print(
                f"   -> {row['station_id']} {station_name} | "
                f"value={row['value']:.3f}, "
                f"score={row['local_anomaly_score']:.3f}, "
                f"R={row['adaptive_R_km']:.3f} km, "
                f"alpha={row['adaptive_alpha']:.3f}"
            )

            anomaly_record = {
                "time": selected_time,
                "station_id": row["station_id"],
                "station_name": station_name,
                "lon": row["lon"],
                "lat": row["lat"],
                "value": row["value"],
                "local_median": row["local_median"],
                "local_scale": row["local_scale"],
                "local_anomaly_score": row["local_anomaly_score"],
                "high_gate_H": high_gate,
                "adaptive_R_km": row["adaptive_R_km"],
                "adaptive_alpha": row["adaptive_alpha"],
            }
            all_anomaly_rows.append(anomaly_record)

        grid_x, grid_y = create_regular_grid(df)

        print(f"[INFO] Grid shape: {grid_x.shape}")
        print(f"[INFO] Grid cells: {grid_x.size}")
        print(f"[INFO] Grid resolution: {GRID_RESOLUTION_KM:.2f} km")

        for method_key, method_name in METHODS:
            print(f"[INFO] Predicting grid for {method_name}...")

            pred_grid = predict_grid(
                method=method_key,
                grid_x=grid_x,
                grid_y=grid_y,
                diag_df=diag
            )

            print(f"[INFO] Computing morphology metrics for {method_name}...")

            metrics = compute_morphology_metrics(
                method_name=method_name,
                pred_grid=pred_grid,
                grid_x=grid_x,
                grid_y=grid_y,
                activated_df=activated_df,
                background_threshold=background_threshold
            )

            metric_record = {
                "time": selected_time,
                "max_rainfall": float(df["value"].max()),
                "mean_rainfall": float(df["value"].mean()),
                "nonzero_count": int((df["value"] > 0).sum()),
                "station_count": int(len(df)),
                "high_gate_H": high_gate,
                "background_threshold": background_threshold,
                "activated_anomaly_count": int(len(activated_df)),
                "activated_station_names": "; ".join(activated_names),
                "activated_values": "; ".join(activated_values),
                "method": metrics["method"],
                "component_area_km2": metrics["component_area_km2"],
                "far_field_leakage_area_km2": metrics["far_field_leakage_area_km2"],
                "leakage_ratio": metrics["leakage_ratio"],
                "peak_preservation_ratio": metrics["peak_preservation_ratio"],
                "component_cell_count": metrics["component_cell_count"],
                "skipped_anomaly_seeds": metrics["skipped_anomaly_seeds"],
                "grid_resolution_km": GRID_RESOLUTION_KM,
            }

            all_metric_rows.append(metric_record)

    metrics_df = pd.DataFrame(all_metric_rows)

    if metrics_df.empty:
        raise RuntimeError("No metrics were generated. Please check selected times.")

    method_order = {"Standard IDW": 0, "AACS-IDW": 1}
    metrics_df["method_order"] = metrics_df["method"].map(method_order)
    metrics_df["time_dt"] = pd.to_datetime(metrics_df["time"])

    metrics_df = metrics_df.sort_values(
        by=["time_dt", "method_order"]
    ).drop(columns=["time_dt", "method_order"]).reset_index(drop=True)

    metrics_df = add_reduction_columns(metrics_df)

    anomaly_df = pd.DataFrame(all_anomaly_rows)

    out_metrics = OUT_DIR / "table4_multitime_rainfall_validation_extended.csv"
    out_metrics_rounded = OUT_DIR / "table4_multitime_rainfall_validation_extended_rounded.csv"
    out_anomalies = OUT_DIR / "table4_multitime_activated_anomalies.csv"

    metrics_df.to_csv(out_metrics, index=False, encoding="utf-8-sig")

    rounded_df = round_output(metrics_df)
    rounded_df.to_csv(out_metrics_rounded, index=False, encoding="utf-8-sig")

    anomaly_df.to_csv(out_anomalies, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 90)
    print("OUTPUT FILES")
    print("=" * 90)
    print(f"[INFO] Saved metrics: {out_metrics}")
    print(f"[INFO] Saved rounded metrics: {out_metrics_rounded}")
    print(f"[INFO] Saved activated anomalies: {out_anomalies}")

    show_cols = [
        "time",
        "max_rainfall",
        "activated_anomaly_count",
        "method",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
        "peak_preservation_change_pct",
    ]

    print("\n" + "=" * 90)
    print("MULTI-TIME RAINFALL VALIDATION SUMMARY")
    print("=" * 90)
    print(rounded_df[show_cols].to_string(index=False))

    aacs_rows = rounded_df[rounded_df["method"] == "AACS-IDW"].copy()

    print("\n" + "=" * 90)
    print("AACS-IDW REDUCTION SUMMARY")
    print("=" * 90)

    summary_cols = [
        "time",
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
        "peak_preservation_ratio",
    ]

    print(aacs_rows[summary_cols].to_string(index=False))

    mean_leakage_reduction = aacs_rows["far_field_leakage_area_reduction_pct"].mean()
    mean_ratio_reduction = aacs_rows["leakage_ratio_reduction_pct"].mean()
    mean_peak = aacs_rows["peak_preservation_ratio"].mean()

    print("\n" + "=" * 90)
    print("MEAN PERFORMANCE ACROSS SELECTED TIME SLICES")
    print("=" * 90)
    print(f"Mean far-field leakage area reduction: {mean_leakage_reduction:.2f}%")
    print(f"Mean leakage ratio reduction: {mean_ratio_reduction:.2f}%")
    print(f"Mean peak preservation ratio: {mean_peak:.4f}")

    print("\n[OK] Batch multi-time morphology validation completed.")


if __name__ == "__main__":
    main()