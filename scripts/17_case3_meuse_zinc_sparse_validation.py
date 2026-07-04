# -*- coding: utf-8 -*-
"""
Case 3: independent sparse-sampling validation using the Meuse zinc dataset.

Purpose:
- Use the Meuse soil heavy-metal dataset as an independent real-world case.
- Construct sparse-observation experiments by repeatedly sampling 40 training
  points from 155 zinc observations.
- Use the remaining observations as independent validation points.
- Compare Standard IDW and AACS-IDW using:
    1) pointwise validation metrics: RMSE, MAE, Bias
    2) morphology metrics on the Meuse prediction grid:
       component area, far-field leakage area, leakage ratio, peak preservation.

Important:
- No additional parameter tuning is performed.
- The same final AACS-IDW configuration used in the rainfall case is applied.

Inputs:
- meuse_dataset/meuse.csv
- meuse_dataset/meuse_grid.csv

Outputs:
- outputs/tables/case3_meuse_zinc_sparse_validation_replicates.csv
- outputs/tables/case3_meuse_zinc_sparse_validation_summary.csv
- outputs/tables/case3_meuse_zinc_sparse_validation_summary_rounded.csv
- outputs/tables/case3_meuse_zinc_sparse_validation_paired_reductions.csv
- outputs/tables/case3_meuse_zinc_activated_anomalies.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_grid_predictions.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_train_points.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_validation_points.csv
"""

from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd


# ============================================================
# 0. Paths and parameters
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_MEUSE_DIRS = [
    PROJECT_ROOT / "meuse_dataset",
    PROJECT_ROOT / "data" / "meuse_dataset",
    PROJECT_ROOT / "data" / "raw" / "meuse_dataset",
    PROJECT_ROOT / "data" / "processed" / "meuse_dataset",
]

MEUSE_DIR = None
for candidate in CANDIDATE_MEUSE_DIRS:
    if (candidate / "meuse.csv").exists() and (candidate / "meuse_grid.csv").exists():
        MEUSE_DIR = candidate
        break

if MEUSE_DIR is None:
    raise FileNotFoundError(
        "Could not find meuse.csv and meuse_grid.csv. "
        "Please place the Meuse files in PROJECT_ROOT/meuse_dataset/."
    )

MEUSE_PATH = MEUSE_DIR / "meuse.csv"
MEUSE_GRID_PATH = MEUSE_DIR / "meuse_grid.csv"

OUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)

OUT_CASE3_DIR = PROJECT_ROOT / "outputs" / "case3_meuse_zinc"
OUT_CASE3_DIR.mkdir(parents=True, exist_ok=True)

# Main variable for Case 3
VARIABLE = "zinc"

# Sparse-sampling design
N_TRAIN = 40
N_REPEATS = 100
MIN_ACTIVATED_ANOMALIES = 2
RANDOM_SEED = 202606

# IDW exponent
P_IDW = 2.0

# Final AACS-IDW parameters from rainfall experiment
AACS_K = 5
AACS_T = 2.0
AACS_HIGH_QUANTILE = 0.80
AACS_LAMBDA_SCALE = 2.5
AACS_ALPHA_MIN = 0.6
AACS_ETA = 0.5
AACS_CORE_RATIO = 0.5

# Morphology settings
CONNECTIVITY = 8


# ============================================================
# 1. Basic utilities
# ============================================================

def robust_mad(values, eps=1e-6):
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return max(1.4826 * mad, eps)


def pairwise_distances(coords):
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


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
# 2. Data loading
# ============================================================

def load_meuse_data():
    meuse = pd.read_csv(MEUSE_PATH)

    required_cols = {"x", "y", VARIABLE}
    missing = required_cols - set(meuse.columns)
    if missing:
        raise ValueError(f"Missing required columns in meuse.csv: {missing}")

    meuse = meuse.copy()
    meuse["sample_id"] = np.arange(len(meuse), dtype=int)

    # Meuse coordinates are in meters. Convert to km for distance calculation.
    meuse["x_km"] = meuse["x"].astype(float) / 1000.0
    meuse["y_km"] = meuse["y"].astype(float) / 1000.0

    meuse = meuse.dropna(subset=["x_km", "y_km", VARIABLE]).reset_index(drop=True)

    return meuse


def load_meuse_grid():
    grid = pd.read_csv(MEUSE_GRID_PATH)

    required_cols = {"x", "y"}
    missing = required_cols - set(grid.columns)
    if missing:
        raise ValueError(f"Missing required columns in meuse_grid.csv: {missing}")

    grid = grid.copy()
    grid["grid_id"] = np.arange(len(grid), dtype=int)
    grid["x_km"] = grid["x"].astype(float) / 1000.0
    grid["y_km"] = grid["y"].astype(float) / 1000.0

    return grid


# ============================================================
# 3. AACS anomaly detection and prediction
# ============================================================

def compute_aacs_parameters(train_df):
    out = train_df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    vals = out[VARIABLE].to_numpy(dtype=float)

    n = len(out)
    k_eff = min(AACS_K, n - 1)

    if k_eff < 1:
        raise ValueError("At least two training points are required.")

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
    out["high_gate_H"] = high_gate

    out["is_activated_anomaly"] = (
        (out[VARIABLE] >= high_gate)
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


def predict_points(query_xy, diag_df, method_key):
    """
    method_key:
        standard
        aacs
    """
    query_xy = np.asarray(query_xy, dtype=float)

    source_xy = diag_df[["x_km", "y_km"]].to_numpy(dtype=float)
    source_z = diag_df[VARIABLE].to_numpy(dtype=float)

    diff = query_xy[:, None, :] - source_xy[None, :, :]
    d = np.sqrt(np.sum(diff ** 2, axis=2))

    exact_mask = d < 1e-12

    d_safe = np.maximum(d, 1e-12)
    base_w = 1.0 / np.power(d_safe, P_IDW)

    if method_key == "standard":
        w = base_w

    elif method_key == "aacs":
        w = base_w.copy()

        activated = diag_df["is_activated_anomaly"].to_numpy(dtype=bool)
        R = diag_df["adaptive_R_km"].to_numpy(dtype=float)
        alpha = diag_df["adaptive_alpha"].to_numpy(dtype=float)

        if np.any(activated):
            u = d_safe / (R[None, :] + 1e-12)
            u_clip = np.minimum(u, 1.0)

            K = smooth_compact_kernel(u)
            P = alpha[None, :] + (1.0 - alpha[None, :]) * (1.0 - u_clip) ** 2

            constrained_w = base_w * K * P
            w[:, activated] = constrained_w[:, activated]

    else:
        raise ValueError(f"Unknown method: {method_key}")

    pred = np.sum(w * source_z[None, :], axis=1) / np.sum(w, axis=1)

    # Exact interpolation protection
    if np.any(exact_mask):
        exact_rows = np.where(np.any(exact_mask, axis=1))[0]

        for r in exact_rows:
            source_idx = np.where(exact_mask[r])[0][0]
            pred[r] = source_z[source_idx]

    return pred


# ============================================================
# 4. Grid structure and morphology metrics
# ============================================================

def build_grid_structure(grid_df):
    xs = np.sort(grid_df["x"].unique())
    ys = np.sort(grid_df["y"].unique())

    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("The prediction grid must contain at least two unique x and y coordinates.")

    x_to_col = {x: i for i, x in enumerate(xs)}
    y_to_row = {y: i for i, y in enumerate(ys)}

    grid = grid_df.copy()
    grid["col"] = grid["x"].map(x_to_col).astype(int)
    grid["row"] = grid["y"].map(y_to_row).astype(int)

    n_rows = len(ys)
    n_cols = len(xs)

    valid_mask = np.zeros((n_rows, n_cols), dtype=bool)
    x_matrix = np.full((n_rows, n_cols), np.nan, dtype=float)
    y_matrix = np.full((n_rows, n_cols), np.nan, dtype=float)

    for _, row in grid.iterrows():
        r = int(row["row"])
        c = int(row["col"])

        valid_mask[r, c] = True
        x_matrix[r, c] = float(row["x_km"])
        y_matrix[r, c] = float(row["y_km"])

    dx_m = float(np.median(np.diff(xs)))
    dy_m = float(np.median(np.diff(ys)))

    cell_area_km2 = (dx_m / 1000.0) * (dy_m / 1000.0)

    grid_xy = grid[["x_km", "y_km"]].to_numpy(dtype=float)
    grid_rows = grid["row"].to_numpy(dtype=int)
    grid_cols = grid["col"].to_numpy(dtype=int)

    return {
        "grid": grid,
        "valid_mask": valid_mask,
        "x_matrix": x_matrix,
        "y_matrix": y_matrix,
        "cell_area_km2": cell_area_km2,
        "grid_xy": grid_xy,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "n_rows": n_rows,
        "n_cols": n_cols,
    }


def nearest_grid_cell(point_xy, grid_info):
    grid_xy = grid_info["grid_xy"]
    grid_rows = grid_info["grid_rows"]
    grid_cols = grid_info["grid_cols"]

    d2 = np.sum((grid_xy - point_xy[None, :]) ** 2, axis=1)
    idx = int(np.argmin(d2))

    return int(grid_rows[idx]), int(grid_cols[idx])


def get_neighbors(r, c, n_rows, n_cols):
    offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    for dr, dc in offsets:
        rr = r + dr
        cc = c + dc

        if 0 <= rr < n_rows and 0 <= cc < n_cols:
            yield rr, cc


def connected_component_from_seed(high_mask, valid_mask, seed_rc):
    n_rows, n_cols = high_mask.shape
    seed_r, seed_c = seed_rc

    component = np.zeros_like(high_mask, dtype=bool)

    if not valid_mask[seed_r, seed_c]:
        return component

    if not high_mask[seed_r, seed_c]:
        return component

    q = deque()
    q.append((seed_r, seed_c))
    component[seed_r, seed_c] = True

    while q:
        r, c = q.popleft()

        for rr, cc in get_neighbors(r, c, n_rows, n_cols):
            if (
                valid_mask[rr, cc]
                and high_mask[rr, cc]
                and not component[rr, cc]
            ):
                component[rr, cc] = True
                q.append((rr, cc))

    return component


def build_anomaly_component_mask(high_mask, grid_info, activated_df):
    selected_mask = np.zeros_like(high_mask, dtype=bool)
    skipped_count = 0

    for _, row in activated_df.iterrows():
        point_xy = np.array([float(row["x_km"]), float(row["y_km"])], dtype=float)
        seed_rc = nearest_grid_cell(point_xy, grid_info)

        comp = connected_component_from_seed(
            high_mask=high_mask,
            valid_mask=grid_info["valid_mask"],
            seed_rc=seed_rc,
        )

        if np.any(comp):
            selected_mask = selected_mask | comp
        else:
            skipped_count += 1

    return selected_mask, skipped_count


def compute_peak_preservation(pred_matrix, grid_info, activated_df):
    ratios = []

    for _, row in activated_df.iterrows():
        point_xy = np.array([float(row["x_km"]), float(row["y_km"])], dtype=float)
        r, c = nearest_grid_cell(point_xy, grid_info)

        pred_val = float(pred_matrix[r, c])
        obs_val = float(row[VARIABLE])

        if obs_val > 0 and np.isfinite(pred_val):
            ratios.append(pred_val / obs_val)

    if not ratios:
        return np.nan

    return float(np.mean(ratios))


def compute_morphology_metrics(method_name, pred_grid_vector, grid_info,
                               diag_df, background_threshold):
    grid = grid_info["grid"]
    valid_mask = grid_info["valid_mask"]

    pred_matrix = np.full(valid_mask.shape, np.nan, dtype=float)

    rows = grid["row"].to_numpy(dtype=int)
    cols = grid["col"].to_numpy(dtype=int)

    pred_matrix[rows, cols] = pred_grid_vector

    high_mask = (pred_matrix >= background_threshold) & valid_mask

    activated_df = diag_df[diag_df["is_activated_anomaly"]].copy().reset_index(drop=True)

    if activated_df.empty:
        return {
            "method": method_name,
            "component_area_km2": np.nan,
            "far_field_leakage_area_km2": np.nan,
            "leakage_ratio": np.nan,
            "peak_preservation_ratio": np.nan,
            "component_cell_count": 0,
            "skipped_anomaly_seeds": np.nan,
        }

    selected_mask, skipped_count = build_anomaly_component_mask(
        high_mask=high_mask,
        grid_info=grid_info,
        activated_df=activated_df,
    )

    cell_area_km2 = grid_info["cell_area_km2"]

    component_cell_count = int(np.sum(selected_mask))
    component_area_km2 = component_cell_count * cell_area_km2

    peak_preservation_ratio = compute_peak_preservation(
        pred_matrix=pred_matrix,
        grid_info=grid_info,
        activated_df=activated_df,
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

    selected_x = grid_info["x_matrix"][selected_mask]
    selected_y = grid_info["y_matrix"][selected_mask]

    selected_xy = np.column_stack([selected_x, selected_y])

    anomaly_xy = activated_df[["x_km", "y_km"]].to_numpy(dtype=float)
    anomaly_R = activated_df["adaptive_R_km"].to_numpy(dtype=float)

    D = np.sqrt(np.sum((selected_xy[:, None, :] - anomaly_xy[None, :, :]) ** 2, axis=2))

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
# 5. Reduction summaries
# ============================================================

def compute_paired_reductions(metrics_df):
    rows = []

    for rep, g in metrics_df.groupby("repeat_id"):
        standard = g[g["method"] == "Standard IDW"]
        aacs = g[g["method"] == "AACS-IDW"]

        if standard.empty or aacs.empty:
            continue

        std = standard.iloc[0]
        ac = aacs.iloc[0]

        def reduction(std_value, aacs_value):
            std_value = float(std_value)
            aacs_value = float(aacs_value)

            if abs(std_value) < 1e-12:
                return np.nan

            return (std_value - aacs_value) / std_value * 100.0

        def change(std_value, aacs_value):
            std_value = float(std_value)
            aacs_value = float(aacs_value)

            if abs(std_value) < 1e-12:
                return np.nan

            return (aacs_value - std_value) / std_value * 100.0

        rows.append({
            "repeat_id": rep,
            "activated_anomaly_count": int(std["activated_anomaly_count"]),
            "rmse_reduction_pct": reduction(std["rmse"], ac["rmse"]),
            "mae_reduction_pct": reduction(std["mae"], ac["mae"]),
            "component_area_reduction_pct": reduction(
                std["component_area_km2"], ac["component_area_km2"]
            ),
            "far_field_leakage_area_reduction_pct": reduction(
                std["far_field_leakage_area_km2"], ac["far_field_leakage_area_km2"]
            ),
            "leakage_ratio_reduction_pct": reduction(
                std["leakage_ratio"], ac["leakage_ratio"]
            ),
            "peak_preservation_change_pct": change(
                std["peak_preservation_ratio"], ac["peak_preservation_ratio"]
            ),
        })

    return pd.DataFrame(rows)


def summarize_metrics(metrics_df):
    metric_cols = [
        "rmse",
        "mae",
        "bias",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
        "activated_anomaly_count",
    ]

    summary = metrics_df.groupby("method")[metric_cols].agg(["mean", "std"]).reset_index()

    # Flatten columns
    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    return summary


def summarize_reductions(paired_df):
    reduction_cols = [
        "rmse_reduction_pct",
        "mae_reduction_pct",
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
        "peak_preservation_change_pct",
    ]

    rows = []

    for col in reduction_cols:
        values = paired_df[col].dropna().to_numpy(dtype=float)

        rows.append({
            "metric": col,
            "mean": float(np.mean(values)) if len(values) else np.nan,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "min": float(np.min(values)) if len(values) else np.nan,
            "max": float(np.max(values)) if len(values) else np.nan,
        })

    return pd.DataFrame(rows)


# ============================================================
# 6. Representative replicate export
# ============================================================

def choose_representative_repeat(paired_df):
    valid = paired_df.dropna(subset=["far_field_leakage_area_reduction_pct"]).copy()

    if valid.empty:
        return int(paired_df["repeat_id"].iloc[0])

    median_reduction = float(valid["far_field_leakage_area_reduction_pct"].median())

    valid["distance_to_median"] = np.abs(
        valid["far_field_leakage_area_reduction_pct"] - median_reduction
    )

    chosen = valid.sort_values("distance_to_median").iloc[0]

    return int(chosen["repeat_id"])


def export_representative_repeat(representative_id, samples_df, meuse_df, grid_df, grid_info):
    sample_row = samples_df[samples_df["repeat_id"] == representative_id].iloc[0]

    train_ids = [
        int(x) for x in str(sample_row["train_sample_ids"]).split(";")
        if str(x).strip() != ""
    ]

    train_df = meuse_df[meuse_df["sample_id"].isin(train_ids)].copy().reset_index(drop=True)
    validation_df = meuse_df[~meuse_df["sample_id"].isin(train_ids)].copy().reset_index(drop=True)

    diag = compute_aacs_parameters(train_df)

    grid_xy = grid_info["grid"][["x_km", "y_km"]].to_numpy(dtype=float)

    standard_grid = predict_points(grid_xy, diag, "standard")
    aacs_grid = predict_points(grid_xy, diag, "aacs")

    grid_out = grid_info["grid"].copy()
    grid_out["standard_idw_zinc"] = standard_grid
    grid_out["aacs_idw_zinc"] = aacs_grid
    grid_out["standard_minus_aacs"] = standard_grid - aacs_grid

    activated_df = diag[diag["is_activated_anomaly"]].copy().reset_index(drop=True)

    train_out = diag.copy()
    validation_out = validation_df.copy()

    grid_out_path = OUT_CASE3_DIR / "case3_meuse_zinc_representative_grid_predictions.csv"
    train_out_path = OUT_CASE3_DIR / "case3_meuse_zinc_representative_train_points.csv"
    validation_out_path = OUT_CASE3_DIR / "case3_meuse_zinc_representative_validation_points.csv"
    activated_out_path = OUT_CASE3_DIR / "case3_meuse_zinc_representative_activated_anomalies.csv"

    grid_out.to_csv(grid_out_path, index=False, encoding="utf-8-sig")
    train_out.to_csv(train_out_path, index=False, encoding="utf-8-sig")
    validation_out.to_csv(validation_out_path, index=False, encoding="utf-8-sig")
    activated_df.to_csv(activated_out_path, index=False, encoding="utf-8-sig")

    return {
        "grid": grid_out_path,
        "train": train_out_path,
        "validation": validation_out_path,
        "activated": activated_out_path,
    }


# ============================================================
# 7. Main workflow
# ============================================================

METHODS = [
    ("standard", "Standard IDW"),
    ("aacs", "AACS-IDW"),
]


def main():
    print("=" * 92)
    print("Case 3: Meuse zinc sparse-sampling validation")
    print("=" * 92)

    print(f"[INFO] Meuse directory: {MEUSE_DIR}")
    print(f"[INFO] Variable: {VARIABLE}")
    print(f"[INFO] Training points per repeat: {N_TRAIN}")
    print(f"[INFO] Repeats: {N_REPEATS}")
    print(f"[INFO] Minimum activated anomalies per repeat: {MIN_ACTIVATED_ANOMALIES}")
    print(f"[INFO] Random seed: {RANDOM_SEED}")

    meuse_df = load_meuse_data()
    grid_df = load_meuse_grid()
    grid_info = build_grid_structure(grid_df)

    if len(meuse_df) <= N_TRAIN:
        raise ValueError("N_TRAIN must be smaller than the total number of Meuse samples.")

    print("\n" + "-" * 92)
    print("[INFO] Data overview")
    print("-" * 92)
    print(f"Meuse samples: {len(meuse_df)}")
    print(f"Meuse grid points: {len(grid_df)}")
    print(f"Grid cell area: {grid_info['cell_area_km2']:.6f} km^2")
    print(f"{VARIABLE} min: {meuse_df[VARIABLE].min():.3f}")
    print(f"{VARIABLE} median: {meuse_df[VARIABLE].median():.3f}")
    print(f"{VARIABLE} mean: {meuse_df[VARIABLE].mean():.3f}")
    print(f"{VARIABLE} 80% quantile: {meuse_df[VARIABLE].quantile(0.80):.3f}")
    print(f"{VARIABLE} max: {meuse_df[VARIABLE].max():.3f}")

    rng = np.random.default_rng(RANDOM_SEED)

    metric_rows = []
    anomaly_rows = []
    sample_rows = []

    accepted = 0
    attempts = 0
    max_attempts = N_REPEATS * 200

    grid_xy = grid_info["grid"][["x_km", "y_km"]].to_numpy(dtype=float)

    while accepted < N_REPEATS and attempts < max_attempts:
        attempts += 1

        train_pos = rng.choice(len(meuse_df), size=N_TRAIN, replace=False)

        train_df = meuse_df.iloc[train_pos].copy().reset_index(drop=True)
        validation_df = meuse_df.drop(meuse_df.index[train_pos]).copy().reset_index(drop=True)

        diag = compute_aacs_parameters(train_df)

        activated_df = diag[diag["is_activated_anomaly"]].copy().reset_index(drop=True)

        if len(activated_df) < MIN_ACTIVATED_ANOMALIES:
            continue

        repeat_id = accepted

        train_sample_ids = train_df["sample_id"].astype(str).tolist()
        validation_sample_ids = validation_df["sample_id"].astype(str).tolist()

        high_gate = float(diag["high_gate_H"].iloc[0])

        background_threshold = float(
            diag.loc[~diag["is_activated_anomaly"], VARIABLE].mean()
        )

        sample_rows.append({
            "repeat_id": repeat_id,
            "train_sample_ids": ";".join(train_sample_ids),
            "validation_sample_ids": ";".join(validation_sample_ids),
            "train_count": int(len(train_df)),
            "validation_count": int(len(validation_df)),
            "activated_anomaly_count": int(len(activated_df)),
            "high_gate_H": high_gate,
            "background_threshold": background_threshold,
        })

        for _, row in activated_df.iterrows():
            anomaly_rows.append({
                "repeat_id": repeat_id,
                "sample_id": int(row["sample_id"]),
                "x": row["x"],
                "y": row["y"],
                "x_km": row["x_km"],
                "y_km": row["y_km"],
                VARIABLE: row[VARIABLE],
                "local_median": row["local_median"],
                "local_scale": row["local_scale"],
                "local_anomaly_score": row["local_anomaly_score"],
                "high_gate_H": high_gate,
                "adaptive_R_km": row["adaptive_R_km"],
                "adaptive_alpha": row["adaptive_alpha"],
            })

        validation_xy = validation_df[["x_km", "y_km"]].to_numpy(dtype=float)
        validation_true = validation_df[VARIABLE].to_numpy(dtype=float)

        for method_key, method_name in METHODS:
            validation_pred = predict_points(validation_xy, diag, method_key)

            grid_pred = predict_points(grid_xy, diag, method_key)

            morph = compute_morphology_metrics(
                method_name=method_name,
                pred_grid_vector=grid_pred,
                grid_info=grid_info,
                diag_df=diag,
                background_threshold=background_threshold,
            )

            metric_rows.append({
                "repeat_id": repeat_id,
                "variable": VARIABLE,
                "method": method_name,
                "train_count": int(len(train_df)),
                "validation_count": int(len(validation_df)),
                "activated_anomaly_count": int(len(activated_df)),
                "high_gate_H": high_gate,
                "background_threshold": background_threshold,
                "rmse": rmse(validation_true, validation_pred),
                "mae": mae(validation_true, validation_pred),
                "bias": bias(validation_true, validation_pred),
                "component_area_km2": morph["component_area_km2"],
                "far_field_leakage_area_km2": morph["far_field_leakage_area_km2"],
                "leakage_ratio": morph["leakage_ratio"],
                "peak_preservation_ratio": morph["peak_preservation_ratio"],
                "component_cell_count": morph["component_cell_count"],
                "skipped_anomaly_seeds": morph["skipped_anomaly_seeds"],
                "grid_cell_area_km2": grid_info["cell_area_km2"],
            })

        accepted += 1

        if accepted % 10 == 0:
            print(f"[INFO] Accepted repeats: {accepted}/{N_REPEATS} | attempts: {attempts}")

    if accepted < N_REPEATS:
        raise RuntimeError(
            f"Only accepted {accepted} repeats after {attempts} attempts. "
            f"Try lowering MIN_ACTIVATED_ANOMALIES."
        )

    metrics_df = pd.DataFrame(metric_rows)
    anomaly_df = pd.DataFrame(anomaly_rows)
    samples_df = pd.DataFrame(sample_rows)

    paired_df = compute_paired_reductions(metrics_df)
    summary_df = summarize_metrics(metrics_df)
    reduction_summary_df = summarize_reductions(paired_df)

    representative_id = choose_representative_repeat(paired_df)
    rep_paths = export_representative_repeat(
        representative_id=representative_id,
        samples_df=samples_df,
        meuse_df=meuse_df,
        grid_df=grid_df,
        grid_info=grid_info,
    )

    # Save outputs
    out_replicates = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_validation_replicates.csv"
    out_summary = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_validation_summary.csv"
    out_summary_rounded = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_validation_summary_rounded.csv"
    out_reductions = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_validation_paired_reductions.csv"
    out_reduction_summary = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_validation_reduction_summary.csv"
    out_anomalies = OUT_TABLE_DIR / "case3_meuse_zinc_activated_anomalies.csv"
    out_samples = OUT_TABLE_DIR / "case3_meuse_zinc_sparse_samples.csv"

    metrics_df.to_csv(out_replicates, index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    paired_df.to_csv(out_reductions, index=False, encoding="utf-8-sig")
    reduction_summary_df.to_csv(out_reduction_summary, index=False, encoding="utf-8-sig")
    anomaly_df.to_csv(out_anomalies, index=False, encoding="utf-8-sig")
    samples_df.to_csv(out_samples, index=False, encoding="utf-8-sig")

    summary_rounded = summary_df.copy()
    for col in summary_rounded.columns:
        if col != "method":
            summary_rounded[col] = pd.to_numeric(summary_rounded[col], errors="coerce").round(4)

    summary_rounded.to_csv(out_summary_rounded, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 92)
    print("OUTPUT FILES")
    print("=" * 92)
    print(f"[INFO] Replicate metrics: {out_replicates}")
    print(f"[INFO] Method summary: {out_summary}")
    print(f"[INFO] Rounded method summary: {out_summary_rounded}")
    print(f"[INFO] Paired reductions: {out_reductions}")
    print(f"[INFO] Reduction summary: {out_reduction_summary}")
    print(f"[INFO] Activated anomalies: {out_anomalies}")
    print(f"[INFO] Sparse sample IDs: {out_samples}")

    print("\n[INFO] Representative repeat selected for possible mapping:")
    print(f"repeat_id = {representative_id}")
    for key, path in rep_paths.items():
        print(f"[INFO] representative {key}: {path}")

    print("\n" + "=" * 92)
    print("CASE 3 METHOD SUMMARY: MEAN ± STD ACROSS SPARSE-SAMPLING REPEATS")
    print("=" * 92)

    show_summary_cols = [
        "method",
        "rmse_mean", "rmse_std",
        "mae_mean", "mae_std",
        "bias_mean", "bias_std",
        "component_area_km2_mean", "component_area_km2_std",
        "far_field_leakage_area_km2_mean", "far_field_leakage_area_km2_std",
        "leakage_ratio_mean", "leakage_ratio_std",
        "peak_preservation_ratio_mean", "peak_preservation_ratio_std",
        "activated_anomaly_count_mean",
    ]

    print(summary_rounded[show_summary_cols].to_string(index=False))

    print("\n" + "=" * 92)
    print("CASE 3 PAIRED REDUCTION SUMMARY: AACS-IDW RELATIVE TO STANDARD IDW")
    print("=" * 92)

    reduction_summary_rounded = reduction_summary_df.copy()
    for col in ["mean", "std", "min", "max"]:
        reduction_summary_rounded[col] = reduction_summary_rounded[col].round(2)

    print(reduction_summary_rounded.to_string(index=False))

    print("\n" + "=" * 92)
    print("KEY TAKEAWAYS")
    print("=" * 92)

    def get_reduction_mean(metric_name):
        row = reduction_summary_df[reduction_summary_df["metric"] == metric_name]
        if row.empty:
            return np.nan
        return float(row["mean"].iloc[0])

    print(
        f"Mean RMSE reduction: "
        f"{get_reduction_mean('rmse_reduction_pct'):.2f}%"
    )
    print(
        f"Mean MAE reduction: "
        f"{get_reduction_mean('mae_reduction_pct'):.2f}%"
    )
    print(
        f"Mean far-field leakage area reduction: "
        f"{get_reduction_mean('far_field_leakage_area_reduction_pct'):.2f}%"
    )
    print(
        f"Mean leakage ratio reduction: "
        f"{get_reduction_mean('leakage_ratio_reduction_pct'):.2f}%"
    )

    aacs_peak_mean = summary_df.loc[
        summary_df["method"] == "AACS-IDW",
        "peak_preservation_ratio_mean"
    ].iloc[0]

    print(f"Mean AACS-IDW peak preservation ratio: {aacs_peak_mean:.4f}")

    print("\n[OK] Case 3 Meuse zinc sparse-sampling validation completed.")


if __name__ == "__main__":
    main()