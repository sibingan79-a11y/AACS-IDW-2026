# -*- coding: utf-8 -*-
"""
Figure 5: Sensitivity analysis of AACS-IDW to lambda and eta

Purpose:
- Evaluate the sensitivity of AACS-IDW to:
    lambda_scale: adaptive influence radius scaling factor
    eta: attenuation response parameter

The script performs LOOCV for each lambda x eta combination and outputs:
1. outputs/tables/fig5_lambda_eta_sensitivity.csv
2. outputs/tables/fig5_lambda_eta_sensitivity_pivot_rmse.csv
3. outputs/tables/fig5_lambda_eta_sensitivity_pivot_mae.csv
4. outputs/tables/fig5_standard_idw_baseline.csv
5. outputs/figures/figure5_lambda_eta_sensitivity.svg

Figure 5 contains:
(a) Time-mean RMSE sensitivity
(b) Time-mean MAE sensitivity

No Matplotlib is used. The figure is written directly as SVG.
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

OUT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Projection
TRANSFORMER_TO_UTM = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32649",
    always_xy=True
)

# Fixed IDW and AACS-IDW parameters
P_IDW = 2.0
AACS_K = 5
AACS_T = 2.0
AACS_HIGH_QUANTILE = 0.80
AACS_ALPHA_MIN = 0.6
AACS_CORE_RATIO = 0.5

# Sensitivity ranges
LAMBDA_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0]
ETA_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5]

# Selected final parameter combination
SELECTED_LAMBDA = 2.5
SELECTED_ETA = 0.5


# ============================================================
# 1. Basic utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    """Project lon/lat to EPSG:32649 and return coordinates in kilometers."""
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return (
        np.asarray(x_m, dtype=float) / 1000.0,
        np.asarray(y_m, dtype=float) / 1000.0
    )


def load_processed_data(csv_path):
    """Load processed rainfall data and add projected coordinates."""
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    required_cols = {"station_id", "lon", "lat", "time", "value"}
    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy().reset_index(drop=True)

    x_km, y_km = project_lonlat_to_km(
        df["lon"].values,
        df["lat"].values
    )

    df["x_km"] = x_km
    df["y_km"] = y_km

    return df


def pairwise_distances(coords):
    """Pairwise Euclidean distance matrix in kilometers."""
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def robust_mad(values, eps=1e-6):
    """Robust local scale using MAD * 1.4826."""
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return max(1.4826 * mad, eps)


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
# 2. AACS-IDW functions
# ============================================================

def compute_aacs_parameters(
    train_df,
    lambda_scale,
    eta,
    k=AACS_K,
    T=AACS_T,
    high_quantile=AACS_HIGH_QUANTILE,
    alpha_min=AACS_ALPHA_MIN,
):
    """
    Compute activated anomalies and adaptive parameters using training data only.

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

    out.loc[~out["is_activated_anomaly"], "adaptive_R_km"] = np.inf
    out.loc[~out["is_activated_anomaly"], "adaptive_alpha"] = 1.0

    return out


def smooth_compact_kernel(u, core_ratio=AACS_CORE_RATIO):
    """
    Smooth compact-support kernel K(u).

    K(u) = 1,                    0 <= u <= core_ratio
         = 1 - 3s^2 + 2s^3,      core_ratio < u < 1
         = 0,                    u >= 1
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


def standard_idw_predict_one(x_target, y_target, train_df, p=P_IDW):
    """Standard IDW prediction at one target point."""
    x_src = train_df["x_km"].to_numpy(dtype=float)
    y_src = train_df["y_km"].to_numpy(dtype=float)
    z_src = train_df["value"].to_numpy(dtype=float)

    d = np.sqrt((x_src - x_target) ** 2 + (y_src - y_target) ** 2)

    if np.any(d < 1e-12):
        return float(z_src[np.argmin(d)])

    w = 1.0 / np.power(d, p)

    return float(np.sum(w * z_src) / np.sum(w))


def aacs_idw_predict_one(
    x_target,
    y_target,
    train_diag_df,
    p=P_IDW,
    core_ratio=AACS_CORE_RATIO,
):
    """
    AACS-IDW prediction at one target point.

    For activated anomalies:
        w_i' = d_i^{-p} * K(d_i / R_i) * P_i(d_i / R_i)

    where:
        P_i(u) = alpha_i + (1 - alpha_i) * (1 - min(u, 1))^2
    """
    x_src = train_diag_df["x_km"].to_numpy(dtype=float)
    y_src = train_diag_df["y_km"].to_numpy(dtype=float)
    z_src = train_diag_df["value"].to_numpy(dtype=float)

    activated = train_diag_df["is_activated_anomaly"].to_numpy(dtype=bool)
    R = train_diag_df["adaptive_R_km"].to_numpy(dtype=float)
    alpha = train_diag_df["adaptive_alpha"].to_numpy(dtype=float)

    d = np.sqrt((x_src - x_target) ** 2 + (y_src - y_target) ** 2)

    if np.any(d < 1e-12):
        return float(z_src[np.argmin(d)])

    base_w = 1.0 / np.power(d, p)
    w = base_w.copy()

    if np.any(activated):
        u = d / (R + 1e-12)
        u_clip = np.minimum(u, 1.0)

        K = smooth_compact_kernel(u, core_ratio=core_ratio)
        P = alpha + (1.0 - alpha) * (1.0 - u_clip) ** 2

        constrained_w = base_w * K * P
        w[activated] = constrained_w[activated]

    sum_w = np.sum(w)

    if sum_w <= 1e-12:
        return float(np.mean(z_src))

    return float(np.sum(w * z_src) / sum_w)


# ============================================================
# 3. LOOCV functions
# ============================================================

def run_standard_loocv_for_time_slice(time_df):
    """Run Standard IDW LOOCV for one time slice."""
    time_df = time_df.copy().reset_index(drop=True)

    observed = []
    predicted = []

    for holdout_idx in range(len(time_df)):
        test_row = time_df.iloc[holdout_idx]
        train_df = time_df.drop(index=holdout_idx).reset_index(drop=True)

        pred = standard_idw_predict_one(
            x_target=float(test_row["x_km"]),
            y_target=float(test_row["y_km"]),
            train_df=train_df,
            p=P_IDW
        )

        observed.append(float(test_row["value"]))
        predicted.append(pred)

    return np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)


def run_aacs_loocv_for_time_slice(time_df, lambda_scale, eta):
    """
    Run AACS-IDW LOOCV for one time slice.
    Anomaly detection and adaptive parameters are recomputed within each fold.
    """
    time_df = time_df.copy().reset_index(drop=True)

    observed = []
    predicted = []

    for holdout_idx in range(len(time_df)):
        test_row = time_df.iloc[holdout_idx]
        train_df = time_df.drop(index=holdout_idx).reset_index(drop=True)

        train_diag = compute_aacs_parameters(
            train_df=train_df,
            lambda_scale=lambda_scale,
            eta=eta
        )

        pred = aacs_idw_predict_one(
            x_target=float(test_row["x_km"]),
            y_target=float(test_row["y_km"]),
            train_diag_df=train_diag,
            p=P_IDW,
            core_ratio=AACS_CORE_RATIO
        )

        observed.append(float(test_row["value"]))
        predicted.append(pred)

    return np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)


def compute_standard_time_mean_baseline(df):
    """Compute time-mean Standard IDW LOOCV baseline."""
    rows = []

    for t, g in df.groupby("time"):
        y_true, y_pred = run_standard_loocv_for_time_slice(g)

        rows.append({
            "time": t,
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "bias": bias(y_true, y_pred),
            "n": len(g),
            "max_observed": float(g["value"].max()),
            "mean_observed": float(g["value"].mean()),
        })

    per_time = pd.DataFrame(rows)

    baseline = {
        "method": "Standard IDW",
        "rmse": float(per_time["rmse"].mean()),
        "mae": float(per_time["mae"].mean()),
        "bias": float(per_time["bias"].mean()),
        "n_time_slices": int(per_time["time"].nunique()),
    }

    return baseline, per_time


def run_sensitivity_for_combo(df, lambda_scale, eta):
    """Run time-mean AACS-IDW LOOCV for one lambda x eta combination."""
    rows = []

    for t, g in df.groupby("time"):
        y_true, y_pred = run_aacs_loocv_for_time_slice(
            time_df=g,
            lambda_scale=lambda_scale,
            eta=eta
        )

        rows.append({
            "time": t,
            "lambda_scale": lambda_scale,
            "eta": eta,
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "bias": bias(y_true, y_pred),
            "n": len(g),
            "max_observed": float(g["value"].max()),
            "mean_observed": float(g["value"].mean()),
        })

    per_time = pd.DataFrame(rows)

    summary = {
        "lambda_scale": lambda_scale,
        "eta": eta,
        "rmse": float(per_time["rmse"].mean()),
        "mae": float(per_time["mae"].mean()),
        "bias": float(per_time["bias"].mean()),
        "n_time_slices": int(per_time["time"].nunique()),
        "mean_max_observed": float(per_time["max_observed"].mean()),
        "mean_observed": float(per_time["mean_observed"].mean()),
    }

    return summary, per_time


# ============================================================
# 4. SVG drawing utilities
# ============================================================

def svg_x(x, x_min, x_max, plot_x, plot_w):
    return plot_x + (x - x_min) / (x_max - x_min) * plot_w


def svg_y(y, y_min, y_max, plot_y, plot_h):
    return plot_y + plot_h - (y - y_min) / (y_max - y_min) * plot_h


def polyline_points(x_values, y_values, sx, sy):
    pts = []

    for x, y in zip(x_values, y_values):
        pts.append(f"{sx(float(x)):.2f},{sy(float(y)):.2f}")

    return " ".join(pts)


def nice_axis_limits(values, pad_ratio=0.10):
    """Generate compact y-axis limits with padding."""
    values = np.asarray(values, dtype=float)

    v_min = float(np.min(values))
    v_max = float(np.max(values))

    if abs(v_max - v_min) < 1e-12:
        return v_min - 0.1, v_max + 0.1

    pad = (v_max - v_min) * pad_ratio

    return v_min - pad, v_max + pad


def format_metric_tick(value):
    return f"{value:.3f}"


def draw_panel(
    svg,
    panel_label,
    metric_name,
    y_label,
    data_df,
    baseline_value,
    colors,
    plot_x,
    plot_y,
    plot_w,
    plot_h,
    y_min,
    y_max,
    show_legend=False,
):
    """Draw one sensitivity panel."""
    x_min = min(LAMBDA_VALUES)
    x_max = max(LAMBDA_VALUES)

    def sx(x):
        return svg_x(x, x_min, x_max, plot_x, plot_w)

    def sy(y):
        return svg_y(y, y_min, y_max, plot_y, plot_h)

    svg.append(
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" '
        f'fill="white" stroke="black" stroke-width="1.2"/>'
    )

    svg.append(
        f'<text x="{plot_x}" y="{plot_y - 12}" '
        f'font-family="Times New Roman" font-size="16" font-weight="bold">'
        f'{panel_label}</text>'
    )

    x_ticks = LAMBDA_VALUES
    y_ticks = np.linspace(y_min, y_max, 5)

    for yt in y_ticks:
        y_pos = sy(yt)

        svg.append(
            f'<line x1="{plot_x}" y1="{y_pos:.2f}" '
            f'x2="{plot_x + plot_w}" y2="{y_pos:.2f}" '
            f'stroke="#dddddd" stroke-width="0.8" stroke-dasharray="3,3"/>'
        )

        svg.append(
            f'<line x1="{plot_x}" y1="{y_pos:.2f}" '
            f'x2="{plot_x - 5}" y2="{y_pos:.2f}" '
            f'stroke="black" stroke-width="1.0"/>'
        )

        svg.append(
            f'<text x="{plot_x - 9}" y="{y_pos + 4:.2f}" '
            f'text-anchor="end" font-family="Times New Roman" font-size="12">'
            f'{format_metric_tick(yt)}</text>'
        )

    for xt in x_ticks:
        x_pos = sx(xt)

        svg.append(
            f'<line x1="{x_pos:.2f}" y1="{plot_y + plot_h}" '
            f'x2="{x_pos:.2f}" y2="{plot_y + plot_h + 5}" '
            f'stroke="black" stroke-width="1.0"/>'
        )

        svg.append(
            f'<text x="{x_pos:.2f}" y="{plot_y + plot_h + 22}" '
            f'text-anchor="middle" font-family="Times New Roman" font-size="12">'
            f'{xt:.1f}</text>'
        )

    svg.append(
        f'<line x1="{plot_x}" y1="{sy(baseline_value):.2f}" '
        f'x2="{plot_x + plot_w}" y2="{sy(baseline_value):.2f}" '
        f'stroke="#777777" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )

    svg.append(
        f'<text x="{plot_x + plot_w - 3}" y="{sy(baseline_value) - 5:.2f}" '
        f'text-anchor="end" font-family="Times New Roman" font-size="11" fill="#555555">'
        f'Standard IDW</text>'
    )

    for eta in ETA_VALUES:
        sub = (
            data_df[data_df["eta"] == eta]
            .sort_values("lambda_scale")
            .reset_index(drop=True)
        )

        x_vals = sub["lambda_scale"].to_numpy(dtype=float)
        y_vals = sub[metric_name].to_numpy(dtype=float)

        color = colors[eta]
        pts = polyline_points(x_vals, y_vals, sx, sy)

        svg.append(
            f'<polyline points="{pts}" fill="none" '
            f'stroke="{color}" stroke-width="2.0"/>'
        )

        for x_val, y_val in zip(x_vals, y_vals):
            svg.append(
                f'<circle cx="{sx(x_val):.2f}" cy="{sy(y_val):.2f}" '
                f'r="3.5" fill="{color}" stroke="white" stroke-width="0.8"/>'
            )

    selected_row = data_df[
        (np.isclose(data_df["lambda_scale"], SELECTED_LAMBDA))
        & (np.isclose(data_df["eta"], SELECTED_ETA))
    ]

    if not selected_row.empty:
        selected_y = float(selected_row[metric_name].iloc[0])

        svg.append(
            f'<circle cx="{sx(SELECTED_LAMBDA):.2f}" cy="{sy(selected_y):.2f}" '
            f'r="6.0" fill="none" stroke="black" stroke-width="2.0"/>'
        )

        svg.append(
            f'<text x="{sx(SELECTED_LAMBDA) + 8:.2f}" y="{sy(selected_y) - 8:.2f}" '
            f'font-family="Times New Roman" font-size="11" fill="black">'
            f'Selected</text>'
        )

    svg.append(
        f'<text x="{plot_x + plot_w / 2}" y="{plot_y + plot_h + 46}" '
        f'text-anchor="middle" font-family="Times New Roman" font-size="14" font-weight="bold">'
        f'lambda</text>'
    )

    svg.append(
        f'<text x="{plot_x - 50}" y="{plot_y + plot_h / 2}" '
        f'text-anchor="middle" font-family="Times New Roman" font-size="14" font-weight="bold" '
        f'transform="rotate(-90, {plot_x - 50}, {plot_y + plot_h / 2})">'
        f'{y_label}</text>'
    )

    if show_legend:
        legend_x = plot_x + plot_w - 120
        legend_y = plot_y + 18
        legend_h = 24 + len(ETA_VALUES) * 20 + 24

        svg.append(
            f'<rect x="{legend_x}" y="{legend_y}" width="108" height="{legend_h}" '
            f'fill="white" stroke="#999999" stroke-width="0.8" opacity="0.96"/>'
        )

        svg.append(
            f'<text x="{legend_x + 10}" y="{legend_y + 18}" '
            f'font-family="Times New Roman" font-size="12" font-weight="bold">'
            f'eta</text>'
        )

        for idx, eta in enumerate(ETA_VALUES):
            y_item = legend_y + 38 + idx * 20
            color = colors[eta]

            svg.append(
                f'<line x1="{legend_x + 10}" y1="{y_item}" '
                f'x2="{legend_x + 35}" y2="{y_item}" '
                f'stroke="{color}" stroke-width="2.0"/>'
            )

            svg.append(
                f'<circle cx="{legend_x + 22.5}" cy="{y_item}" r="3.0" '
                f'fill="{color}" stroke="white" stroke-width="0.6"/>'
            )

            svg.append(
                f'<text x="{legend_x + 43}" y="{y_item + 4}" '
                f'font-family="Times New Roman" font-size="11">'
                f'{eta:.2f}</text>'
            )

        y_item = legend_y + 38 + len(ETA_VALUES) * 20

        svg.append(
            f'<circle cx="{legend_x + 22.5}" cy="{y_item}" r="5.0" '
            f'fill="none" stroke="black" stroke-width="1.5"/>'
        )

        svg.append(
            f'<text x="{legend_x + 43}" y="{y_item + 4}" '
            f'font-family="Times New Roman" font-size="11">'
            f'Selected</text>'
        )


def write_figure5_svg(results_df, baseline, out_svg):
    """Write Figure 5 sensitivity analysis as SVG."""
    width = 980
    height = 420

    panel_w = 370
    panel_h = 260

    left_x = 95
    top_y = 65
    gap = 90
    right_x = left_x + panel_w + gap

    colors = {
        0.25: "#1F77B4",
        0.50: "#2CA02C",
        0.75: "#FF7F0E",
        1.00: "#9467BD",
        1.50: "#D62728",
    }

    rmse_values = list(results_df["rmse"].values) + [baseline["rmse"]]
    mae_values = list(results_df["mae"].values) + [baseline["mae"]]

    rmse_min, rmse_max = nice_axis_limits(rmse_values, pad_ratio=0.15)
    mae_min, mae_max = nice_axis_limits(mae_values, pad_ratio=0.15)

    svg = []

    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    svg.append('<rect width="100%" height="100%" fill="white"/>')

    draw_panel(
        svg=svg,
        panel_label="(a)",
        metric_name="rmse",
        y_label="Time-mean RMSE",
        data_df=results_df,
        baseline_value=baseline["rmse"],
        colors=colors,
        plot_x=left_x,
        plot_y=top_y,
        plot_w=panel_w,
        plot_h=panel_h,
        y_min=rmse_min,
        y_max=rmse_max,
        show_legend=False,
    )

    draw_panel(
        svg=svg,
        panel_label="(b)",
        metric_name="mae",
        y_label="Time-mean MAE",
        data_df=results_df,
        baseline_value=baseline["mae"],
        colors=colors,
        plot_x=right_x,
        plot_y=top_y,
        plot_w=panel_w,
        plot_h=panel_h,
        y_min=mae_min,
        y_max=mae_max,
        show_legend=True,
    )

    svg.append(
        f'<text x="{width / 2}" y="{height - 25}" '
        f'text-anchor="middle" font-family="Times New Roman" font-size="12">'
        f'Fixed parameters: p = 2, k = 5, T = 2.0, high quantile = 0.80, '
        f'alpha_min = 0.6, core ratio = 0.5. Selected setting: lambda = 2.5, eta = 0.5.'
        f'</text>'
    )

    svg.append("</svg>")

    out_svg.write_text("\n".join(svg), encoding="utf-8")


# ============================================================
# 5. Main workflow
# ============================================================

def main():
    print("=" * 80)
    print("Figure 5: lambda x eta sensitivity analysis for AACS-IDW")
    print("=" * 80)

    df = load_processed_data(DATA_PATH)

    print(f"[INFO] Data path: {DATA_PATH}")
    print(f"[INFO] Records: {len(df)}")
    print(f"[INFO] Stations: {df['station_id'].nunique()}")
    print(f"[INFO] Time slices: {df['time'].nunique()}")
    print(f"[INFO] Max rainfall: {df['value'].max():.3f}")

    print("\n[INFO] Computing Standard IDW baseline...")

    baseline, standard_per_time = compute_standard_time_mean_baseline(df)

    baseline_csv = OUT_TABLE_DIR / "fig5_standard_idw_baseline.csv"
    pd.DataFrame([baseline]).to_csv(baseline_csv, index=False, encoding="utf-8-sig")

    standard_per_time_csv = OUT_TABLE_DIR / "fig5_standard_idw_baseline_per_time.csv"
    standard_per_time.to_csv(standard_per_time_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Standard IDW RMSE: {baseline['rmse']:.6f}")
    print(f"[INFO] Standard IDW MAE : {baseline['mae']:.6f}")
    print(f"[INFO] Saved baseline: {baseline_csv}")

    summaries = []
    per_time_all = []

    total = len(LAMBDA_VALUES) * len(ETA_VALUES)
    counter = 0

    for lam in LAMBDA_VALUES:
        for eta in ETA_VALUES:
            counter += 1

            print(
                f"\n[INFO] Running combo {counter}/{total}: "
                f"lambda={lam:.2f}, eta={eta:.2f}"
            )

            summary, per_time = run_sensitivity_for_combo(
                df=df,
                lambda_scale=lam,
                eta=eta
            )

            summaries.append(summary)
            per_time_all.append(per_time)

            print(
                f"       RMSE={summary['rmse']:.6f}, "
                f"MAE={summary['mae']:.6f}, "
                f"Bias={summary['bias']:.6f}"
            )

    results_df = pd.DataFrame(summaries)

    results_df["rmse_change_pct_vs_standard"] = (
        (results_df["rmse"] - baseline["rmse"]) / baseline["rmse"] * 100.0
    )
    results_df["mae_change_pct_vs_standard"] = (
        (results_df["mae"] - baseline["mae"]) / baseline["mae"] * 100.0
    )

    if abs(baseline["bias"]) > 1e-12:
        results_df["abs_bias_change_pct_vs_standard"] = (
            (results_df["bias"].abs() - abs(baseline["bias"]))
            / abs(baseline["bias"])
            * 100.0
        )
    else:
        results_df["abs_bias_change_pct_vs_standard"] = np.nan

    results_df = results_df.sort_values(["lambda_scale", "eta"]).reset_index(drop=True)

    per_time_df = pd.concat(per_time_all, ignore_index=True)

    out_csv = OUT_TABLE_DIR / "fig5_lambda_eta_sensitivity.csv"
    results_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    out_per_time_csv = OUT_TABLE_DIR / "fig5_lambda_eta_sensitivity_per_time.csv"
    per_time_df.to_csv(out_per_time_csv, index=False, encoding="utf-8-sig")

    pivot_rmse = results_df.pivot(
        index="lambda_scale",
        columns="eta",
        values="rmse"
    )

    pivot_mae = results_df.pivot(
        index="lambda_scale",
        columns="eta",
        values="mae"
    )

    pivot_bias = results_df.pivot(
        index="lambda_scale",
        columns="eta",
        values="bias"
    )

    pivot_rmse_csv = OUT_TABLE_DIR / "fig5_lambda_eta_sensitivity_pivot_rmse.csv"
    pivot_mae_csv = OUT_TABLE_DIR / "fig5_lambda_eta_sensitivity_pivot_mae.csv"
    pivot_bias_csv = OUT_TABLE_DIR / "fig5_lambda_eta_sensitivity_pivot_bias.csv"

    pivot_rmse.to_csv(pivot_rmse_csv, encoding="utf-8-sig")
    pivot_mae.to_csv(pivot_mae_csv, encoding="utf-8-sig")
    pivot_bias.to_csv(pivot_bias_csv, encoding="utf-8-sig")

    print(f"\n[INFO] Saved sensitivity summary: {out_csv}")
    print(f"[INFO] Saved per-time sensitivity metrics: {out_per_time_csv}")
    print(f"[INFO] Saved RMSE pivot: {pivot_rmse_csv}")
    print(f"[INFO] Saved MAE pivot: {pivot_mae_csv}")
    print(f"[INFO] Saved Bias pivot: {pivot_bias_csv}")

    fig_svg = OUT_FIG_DIR / "figure5_lambda_eta_sensitivity.svg"

    write_figure5_svg(
        results_df=results_df,
        baseline=baseline,
        out_svg=fig_svg
    )

    print(f"[INFO] Saved Figure 5 SVG: {fig_svg}")

    selected = results_df[
        (np.isclose(results_df["lambda_scale"], SELECTED_LAMBDA))
        & (np.isclose(results_df["eta"], SELECTED_ETA))
    ]

    best_rmse = results_df.sort_values("rmse").iloc[0]
    best_mae = results_df.sort_values("mae").iloc[0]

    print("\n" + "=" * 80)
    print("SELECTED PARAMETER COMBINATION")
    print("=" * 80)

    if not selected.empty:
        row = selected.iloc[0]
        print(
            f"lambda={row['lambda_scale']:.2f}, eta={row['eta']:.2f} | "
            f"RMSE={row['rmse']:.6f}, MAE={row['mae']:.6f}, Bias={row['bias']:.6f}, "
            f"RMSE change={row['rmse_change_pct_vs_standard']:.4f}%, "
            f"MAE change={row['mae_change_pct_vs_standard']:.4f}%"
        )
    else:
        print("[WARNING] Selected parameter combination not found in result table.")

    print("\n" + "=" * 80)
    print("BEST RMSE COMBINATION")
    print("=" * 80)
    print(
        f"lambda={best_rmse['lambda_scale']:.2f}, eta={best_rmse['eta']:.2f} | "
        f"RMSE={best_rmse['rmse']:.6f}, MAE={best_rmse['mae']:.6f}, Bias={best_rmse['bias']:.6f}"
    )

    print("\n" + "=" * 80)
    print("BEST MAE COMBINATION")
    print("=" * 80)
    print(
        f"lambda={best_mae['lambda_scale']:.2f}, eta={best_mae['eta']:.2f} | "
        f"RMSE={best_mae['rmse']:.6f}, MAE={best_mae['mae']:.6f}, Bias={best_mae['bias']:.6f}"
    )

    print("\n" + "=" * 80)
    print("SENSITIVITY SUMMARY TABLE")
    print("=" * 80)
    print(
        results_df[
            [
                "lambda_scale",
                "eta",
                "rmse",
                "mae",
                "bias",
                "rmse_change_pct_vs_standard",
                "mae_change_pct_vs_standard",
            ]
        ].to_string(index=False)
    )

    print("\n[OK] Figure 5 sensitivity analysis completed.")


if __name__ == "__main__":
    main()
