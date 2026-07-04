# -*- coding: utf-8 -*-
"""
Table 3: Ablation morphology metrics for AACS-IDW

Purpose:
This script evaluates whether AACS-IDW reduces bull's-eye spatial artifacts.

Compared methods:
1. Standard IDW
2. Radius-only IDW
3. Attenuation-only IDW
4. AACS-IDW

Metrics:
1. dominant_radius_km
2. component_area_km2
3. far_field_leakage_area_km2
4. leakage_ratio
5. peak_preservation_ratio

Outputs:
- outputs/tables/table3_ablation_morphology_metrics.csv
- outputs/tables/table3_ablation_morphology_metrics_rounded.csv
- outputs/tables/table3_activated_anomalies.csv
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

# Representative time used for Fig. 6 and Fig. 7
SELECTED_TIME = "2025-09-24 20:00:00"

# Projection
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

# Grid settings
GRID_RESOLUTION_KM = 5.0
GRID_BUFFER_KM = 20.0

# 8-connectivity is suitable for continuous raster-like domains
CONNECTIVITY = 8


# ============================================================
# 1. Basic utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    """
    Project longitude/latitude to EPSG:32649 and return km.
    """
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return np.asarray(x_m, dtype=float) / 1000.0, np.asarray(y_m, dtype=float) / 1000.0


def load_time_slice(csv_path, selected_time):
    """
    Load one selected time slice and add projected coordinates.
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    selected_time = pd.to_datetime(selected_time)
    sub = df[df["time"] == selected_time].copy()

    if sub.empty:
        raise ValueError(f"No records found at selected time: {selected_time}")

    sub = sub.sort_values("station_id").reset_index(drop=True)

    x_km, y_km = project_lonlat_to_km(sub["lon"].values, sub["lat"].values)

    sub["x_km"] = x_km
    sub["y_km"] = y_km

    return sub


def pairwise_distances(coords):
    """
    Pairwise Euclidean distance matrix in km.
    """
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def robust_mad(values, eps=1e-6):
    """
    Robust local scale: 1.4826 * MAD.
    """
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return max(1.4826 * mad, eps)


# ============================================================
# 2. AACS anomaly detection
# ============================================================

def compute_aacs_parameters(df):
    """
    Detect activated high-value anomalies and compute adaptive R_i and alpha_i.
    """
    out = df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    values = out["value"].to_numpy(dtype=float)

    n = len(out)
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
        nn_values = values[nn_idx]

        local_median = float(np.median(nn_values))
        local_scale = float(robust_mad(nn_values))

        score = max(0.0, (values[i] - local_median) / local_scale)
        kth_dist = float(dist_i[nn_idx[-1]])

        local_medians.append(local_median)
        local_scales.append(local_scale)
        scores.append(score)
        kth_dists.append(kth_dist)

    high_gate = float(np.quantile(values, AACS_HIGH_QUANTILE))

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

    # Non-activated stations are unconstrained.
    out.loc[~out["is_activated_anomaly"], "adaptive_R_km"] = np.inf
    out.loc[~out["is_activated_anomaly"], "adaptive_alpha"] = 1.0

    return out


def smooth_compact_kernel(u):
    """
    Smooth compact-support kernel.

    K(u) = 1,                         0 <= u <= core_ratio
         = 1 - 3s^2 + 2s^3,           core_ratio < u < 1
         = 0,                         u >= 1
    """
    u = np.asarray(u, dtype=float)
    K = np.zeros_like(u, dtype=float)

    core_mask = (u >= 0.0) & (u <= AACS_CORE_RATIO)
    K[core_mask] = 1.0

    decay_mask = (u > AACS_CORE_RATIO) & (u < 1.0)

    if np.any(decay_mask):
        s = (u[decay_mask] - AACS_CORE_RATIO) / (1.0 - AACS_CORE_RATIO)
        K[decay_mask] = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3

    return K


# ============================================================
# 3. Prediction functions
# ============================================================

def predict_grid(method, grid_x, grid_y, diag_df):
    """
    Predict grid values using one method.

    method:
    - standard
    - radius_only
    - attenuation_only
    - aacs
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

        # Exact interpolation at station location
        if np.any(d < 1e-12):
            pred[idx] = float(z_src[np.argmin(d)])
            continue

        base_w = 1.0 / np.power(d, P_IDW)

        if method == "standard":
            w = base_w

        else:
            w = base_w.copy()

            if np.any(activated):
                u = d / (R + 1e-12)
                u_clip = np.minimum(u, 1.0)

                K = smooth_compact_kernel(u)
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
            pred[idx] = float(np.mean(z_src))
        else:
            pred[idx] = float(np.sum(w * z_src) / sum_w)

    return pred.reshape(grid_x.shape)


# ============================================================
# 4. Grid and morphology functions
# ============================================================

def create_regular_grid(df):
    """
    Create regular grid covering all stations.
    """
    x_min = float(df["x_km"].min()) - GRID_BUFFER_KM
    x_max = float(df["x_km"].max()) + GRID_BUFFER_KM
    y_min = float(df["y_km"].min()) - GRID_BUFFER_KM
    y_max = float(df["y_km"].max()) + GRID_BUFFER_KM

    x_values = np.arange(x_min, x_max + GRID_RESOLUTION_KM, GRID_RESOLUTION_KM)
    y_values = np.arange(y_min, y_max + GRID_RESOLUTION_KM, GRID_RESOLUTION_KM)

    grid_x, grid_y = np.meshgrid(x_values, y_values)

    return grid_x, grid_y


def nearest_grid_cell(x, y, grid_x, grid_y):
    """
    Find nearest grid cell to a point.
    """
    dist2 = (grid_x - x) ** 2 + (grid_y - y) ** 2
    flat_idx = int(np.argmin(dist2))
    return np.unravel_index(flat_idx, grid_x.shape)


def get_neighbors(r, c, n_rows, n_cols):
    """
    8-neighbor cells.
    """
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
    """
    Extract connected high-value component containing seed.
    """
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
    """
    Union of connected high-value components containing activated anomalies.
    """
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
    """
    Mean predicted / observed ratio at activated anomaly locations.
    """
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
    """
    Compute morphology metrics for one method.
    """
    high_mask = pred_grid >= background_threshold

    selected_mask, skipped_count = build_anomaly_component_mask(
        high_mask,
        grid_x,
        grid_y,
        activated_df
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
            "dominant_radius_km": np.nan,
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

    dominant_radius_km = float(np.max(nearest_dist))

    far_field_mask = nearest_dist > nearest_R
    far_field_area_km2 = int(np.sum(far_field_mask)) * cell_area_km2

    leakage_ratio = (
        far_field_area_km2 / component_area_km2
        if component_area_km2 > 0
        else np.nan
    )

    return {
        "method": method_name,
        "dominant_radius_km": dominant_radius_km,
        "component_area_km2": component_area_km2,
        "far_field_leakage_area_km2": far_field_area_km2,
        "leakage_ratio": leakage_ratio,
        "peak_preservation_ratio": peak_preservation_ratio,
        "component_cell_count": component_cell_count,
        "skipped_anomaly_seeds": skipped_count,
    }


# ============================================================
# 5. Main workflow
# ============================================================

METHODS = [
    ("standard", "Standard IDW"),
    ("radius_only", "Radius-only IDW"),
    ("attenuation_only", "Attenuation-only IDW"),
    ("aacs", "AACS-IDW"),
]


def main():
    print("=" * 80)
    print("Table 3: Ablation morphology metrics")
    print("=" * 80)

    # --------------------------------------------------------
    # 5.1 Load data
    # --------------------------------------------------------
    df = load_time_slice(DATA_PATH, SELECTED_TIME)

    print(f"[INFO] Selected time: {SELECTED_TIME}")
    print(f"[INFO] Station count: {len(df)}")
    print(f"[INFO] Max rainfall: {df['value'].max():.3f} mm/h")
    print(f"[INFO] Mean rainfall: {df['value'].mean():.3f} mm/h")

    # --------------------------------------------------------
    # 5.2 Detect anomalies and parameters
    # --------------------------------------------------------
    diag = compute_aacs_parameters(df)

    activated_df = diag[diag["is_activated_anomaly"]].copy().reset_index(drop=True)

    if activated_df.empty:
        raise RuntimeError("No activated anomalies detected at selected time.")

    high_gate = float(diag["high_gate_threshold"].iloc[0])

    # Same background threshold logic used in earlier bull's-eye metrics
    background_threshold = float(
        diag.loc[~diag["is_activated_anomaly"], "value"].mean()
    )

    print(f"[INFO] High-value gate H: {high_gate:.3f} mm/h")
    print(f"[INFO] Background threshold: {background_threshold:.3f} mm/h")
    print(f"[INFO] Activated anomaly count: {len(activated_df)}")

    print("[INFO] Activated anomalies:")
    for _, row in activated_df.iterrows():
        name = row["station_name"] if "station_name" in row else ""
        print(
            f"   -> {row['station_id']} {name} | "
            f"value={row['value']:.3f}, "
            f"score={row['local_anomaly_score']:.3f}, "
            f"R={row['adaptive_R_km']:.3f} km, "
            f"alpha={row['adaptive_alpha']:.3f}"
        )

    activated_csv = OUT_DIR / "table3_activated_anomalies.csv"
    activated_df.to_csv(activated_csv, index=False, encoding="utf-8-sig")
    print(f"[INFO] Saved activated anomalies: {activated_csv}")

    # --------------------------------------------------------
    # 5.3 Create grid
    # --------------------------------------------------------
    grid_x, grid_y = create_regular_grid(df)

    print(f"[INFO] Grid shape: {grid_x.shape}")
    print(f"[INFO] Grid cells: {grid_x.size}")
    print(f"[INFO] Grid resolution: {GRID_RESOLUTION_KM:.2f} km")

    # --------------------------------------------------------
    # 5.4 Predict and compute metrics
    # --------------------------------------------------------
    rows = []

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

        metrics["selected_time"] = SELECTED_TIME
        metrics["background_threshold"] = background_threshold
        metrics["high_gate_H"] = high_gate
        metrics["grid_resolution_km"] = GRID_RESOLUTION_KM

        rows.append(metrics)

    metrics_df = pd.DataFrame(rows)

    # --------------------------------------------------------
    # 5.5 Relative change against Standard IDW
    # --------------------------------------------------------
    baseline = metrics_df[metrics_df["method"] == "Standard IDW"].iloc[0]

    for col in [
        "dominant_radius_km",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
    ]:
        base = float(baseline[col])

        if abs(base) > 1e-12:
            metrics_df[f"{col}_change_pct"] = (
                (metrics_df[col] - base) / base * 100.0
            )
        else:
            metrics_df[f"{col}_change_pct"] = np.nan

    base_peak = float(baseline["peak_preservation_ratio"])

    if abs(base_peak) > 1e-12:
        metrics_df["peak_preservation_ratio_change_pct"] = (
            (metrics_df["peak_preservation_ratio"] - base_peak)
            / base_peak
            * 100.0
        )
    else:
        metrics_df["peak_preservation_ratio_change_pct"] = np.nan

    # --------------------------------------------------------
    # 5.6 Save outputs
    # --------------------------------------------------------
    out_csv = OUT_DIR / "table3_ablation_morphology_metrics.csv"
    metrics_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    rounded_df = metrics_df.copy()

    numeric_cols = rounded_df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if "ratio" in col:
            rounded_df[col] = rounded_df[col].round(4)
        elif "pct" in col:
            rounded_df[col] = rounded_df[col].round(2)
        else:
            rounded_df[col] = rounded_df[col].round(3)

    rounded_csv = OUT_DIR / "table3_ablation_morphology_metrics_rounded.csv"
    rounded_df.to_csv(rounded_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved morphology metrics: {out_csv}")
    print(f"[INFO] Saved rounded morphology metrics: {rounded_csv}")

    # --------------------------------------------------------
    # 5.7 Print main result
    # --------------------------------------------------------
    show_cols = [
        "method",
        "dominant_radius_km",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
        "dominant_radius_km_change_pct",
        "component_area_km2_change_pct",
        "far_field_leakage_area_km2_change_pct",
        "leakage_ratio_change_pct",
    ]

    print("\n" + "=" * 80)
    print("TABLE 3 MORPHOLOGY METRICS")
    print("=" * 80)
    print(metrics_df[show_cols].to_string(index=False))

    print("\n[OK] Table 3 morphology metrics completed.")


if __name__ == "__main__":
    main()