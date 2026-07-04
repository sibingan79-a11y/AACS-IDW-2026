# -*- coding: utf-8 -*-
"""
Figure 7: Profile comparison between Standard IDW and AACS-IDW

This script avoids Matplotlib and writes the figure directly as SVG.
It is designed to prevent Windows Matplotlib backend/DLL crashes.

The figure includes:
1. Standard IDW profile curve
2. AACS-IDW profile curve
3. Observed station values projected onto the profile line
4. High-value threshold H as a reference line

Outputs:
- outputs/figures/figure7_profile_comparison.svg
- outputs/tables/figure7_profile_curves.csv
- outputs/tables/figure7_profile_observed_stations.csv
- outputs/tables/figure7_profile_sample_points.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer


# ============================================================
# 0. Basic paths and settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"

OUT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
OUT_TAB_DIR = PROJECT_ROOT / "outputs" / "tables"

OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_TAB_DIR.mkdir(parents=True, exist_ok=True)

# Representative time step
SELECTED_TIME = "2025-09-24 20:00:00"

# Projection used in the revised experiments
TRANSFORMER_TO_UTM = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32649",
    always_xy=True
)

TRANSFORMER_TO_LONLAT = Transformer.from_crs(
    "EPSG:32649",
    "EPSG:4326",
    always_xy=True
)

# ------------------------------------------------------------
# Profile line endpoints
# Format: (longitude, latitude)
#
# 只要第一版图形不理想，后续主要改这两个点即可。
# ------------------------------------------------------------
# Local profile centered on the strongest activated anomaly.
# The extreme center will be located near the middle of the x-axis.
LOCAL_PROFILE_LENGTH_KM = 300.0

# Direction of the profile line.
# 45° means southwest–northeast direction in projected coordinates.
# If the first result is not ideal, try 30, 45, or 60.
PROFILE_DIRECTION_DEG = 45.0

PROFILE_STEP_KM = 2.0

# Observed stations within this distance from the profile line are plotted.
OBS_BUFFER_KM = 30.0

# Standard IDW exponent
P_IDW = 2.0

# Final AACS-IDW parameters
AACS_K = 5
AACS_T = 2.0
AACS_HIGH_QUANTILE = 0.80
AACS_LAMBDA_SCALE = 2.5
AACS_ALPHA_MIN = 0.6
AACS_ETA = 0.5
AACS_CORE_RATIO = 0.5


# ============================================================
# 1. Projection and data utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    """
    Project lon/lat to EPSG:32649 and return coordinates in kilometers.
    Works for scalars or arrays.
    """
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return (
        np.asarray(x_m, dtype=float) / 1000.0,
        np.asarray(y_m, dtype=float) / 1000.0
    )


def project_km_to_lonlat(x_km, y_km):
    """
    Convert EPSG:32649 coordinates in kilometers back to lon/lat.
    """
    lon, lat = TRANSFORMER_TO_LONLAT.transform(
        np.asarray(x_km, dtype=float) * 1000.0,
        np.asarray(y_km, dtype=float) * 1000.0
    )
    return lon, lat


def load_time_slice(csv_path, selected_time):
    """
    Load one time slice from the processed rainfall CSV.
    Required columns:
    station_id, station_name, lon, lat, time, value
    """
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    t = pd.to_datetime(selected_time)
    sub = df[df["time"] == t].copy()

    if sub.empty:
        raise ValueError(f"No records found for selected time: {selected_time}")

    sub = sub.sort_values("station_id").reset_index(drop=True)

    x_km, y_km = project_lonlat_to_km(
        sub["lon"].values,
        sub["lat"].values
    )

    sub["x_km"] = x_km
    sub["y_km"] = y_km

    return sub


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
    return max(1.4826 * mad, eps)


# ============================================================
# 2. AACS-IDW core functions
# ============================================================

def compute_aacs_anomaly_table(
    df,
    k=AACS_K,
    T=AACS_T,
    high_quantile=AACS_HIGH_QUANTILE,
    lambda_scale=AACS_LAMBDA_SCALE,
    alpha_min=AACS_ALPHA_MIN,
    eta=AACS_ETA,
):
    """
    Detect activated local high-value anomalies for AACS-IDW.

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
    out = df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    vals = out["value"].to_numpy(dtype=float)
    n = len(vals)

    if n <= k:
        raise ValueError(f"Too few stations ({n}) for k={k}.")

    D = pairwise_distances(coords)

    local_medians = []
    local_scales = []
    scores = []
    kth_dists = []

    for i in range(n):
        dist_i = D[i].copy()
        dist_i[i] = np.inf

        nn_idx = np.argsort(dist_i)[:k]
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


def standard_idw_predict_one(x_target, y_target, x_src, y_src, z_src, p=P_IDW):
    """
    Standard IDW prediction at one target point.
    Coordinates are in kilometers.
    """
    d = np.sqrt((x_src - x_target) ** 2 + (y_src - y_target) ** 2)

    if np.any(d < 1e-12):
        return float(z_src[np.argmin(d)])

    w = 1.0 / np.power(d, p)

    return float(np.sum(w * z_src) / np.sum(w))


def aacs_idw_predict_one(
    x_target,
    y_target,
    x_src,
    y_src,
    z_src,
    activated_mask,
    adaptive_R,
    adaptive_alpha,
    p=P_IDW,
    core_ratio=AACS_CORE_RATIO,
):
    """
    AACS-IDW prediction at one target point.

    For activated anomalies:
        w_i' = d_i^{-p} * K(d_i / R_i) * P_i(d_i / R_i)

    where:
        K is the smooth compact-support kernel.
        P_i(u) = alpha_i + (1 - alpha_i) * (1 - min(u, 1))^2

    Non-activated stations use standard IDW weights.
    """
    d = np.sqrt((x_src - x_target) ** 2 + (y_src - y_target) ** 2)

    if np.any(d < 1e-12):
        return float(z_src[np.argmin(d)])

    base_w = 1.0 / np.power(d, p)
    w = base_w.copy()

    if np.any(activated_mask):
        R = adaptive_R.copy()
        alpha = adaptive_alpha.copy()

        u = d / (R + 1e-12)

        K = smooth_compact_kernel(u, core_ratio=core_ratio)

        u_clip = np.minimum(u, 1.0)
        P = alpha + (1.0 - alpha) * (1.0 - u_clip) ** 2

        constrained_w = base_w * K * P

        w[activated_mask] = constrained_w[activated_mask]

    sum_w = np.sum(w)

    if sum_w <= 1e-12:
        return float(np.mean(z_src))

    return float(np.sum(w * z_src) / sum_w)


# ============================================================
# 3. Profile line functions
# ============================================================

def build_centered_profile_points(center_x_km, center_y_km, length_km, direction_deg, step_km):
    """
    Build a local profile line centered on a given point.

    center_x_km, center_y_km:
        Center point in projected kilometers.

    length_km:
        Total profile length.

    direction_deg:
        Profile direction in degrees.
        0° = east-west.
        45° = southwest-northeast.
        90° = south-north.
    """
    theta = np.deg2rad(direction_deg)

    ux = np.cos(theta)
    uy = np.sin(theta)

    half_len = length_km / 2.0

    x0 = center_x_km - half_len * ux
    y0 = center_y_km - half_len * uy
    x1 = center_x_km + half_len * ux
    y1 = center_y_km + half_len * uy

    n_steps = int(np.floor(length_km / step_km))
    distances = np.linspace(0.0, n_steps * step_km, n_steps + 1)

    x_profile = x0 + distances * ux
    y_profile = y0 + distances * uy

    lon_profile, lat_profile = project_km_to_lonlat(x_profile, y_profile)

    profile_df = pd.DataFrame({
        "distance_km": distances,
        "x_km": x_profile,
        "y_km": y_profile,
        "lon": lon_profile,
        "lat": lat_profile,
    })

    return {
        "x0": float(x0),
        "y0": float(y0),
        "x1": float(x1),
        "y1": float(y1),
        "ux": float(ux),
        "uy": float(uy),
        "length_km": float(length_km),
        "center_x_km": float(center_x_km),
        "center_y_km": float(center_y_km),
        "center_distance_km": float(half_len),
        "profile_df": profile_df,
    }

def build_profile_points(start_lonlat, end_lonlat, step_km):
    """
    Build equally spaced sample points along a profile line.
    Coordinates are stored in projected kilometers.
    """
    x0, y0 = project_lonlat_to_km(*start_lonlat)
    x1, y1 = project_lonlat_to_km(*end_lonlat)

    x0 = float(x0)
    y0 = float(y0)
    x1 = float(x1)
    y1 = float(y1)

    dx = x1 - x0
    dy = y1 - y0

    length_km = float(np.sqrt(dx ** 2 + dy ** 2))

    if length_km <= 0:
        raise ValueError("Profile line length must be greater than 0.")

    n_steps = int(np.floor(length_km / step_km))
    distances = np.linspace(0.0, n_steps * step_km, n_steps + 1)

    ux = dx / length_km
    uy = dy / length_km

    x_profile = x0 + distances * ux
    y_profile = y0 + distances * uy

    lon_profile, lat_profile = project_km_to_lonlat(x_profile, y_profile)

    profile_df = pd.DataFrame({
        "distance_km": distances,
        "x_km": x_profile,
        "y_km": y_profile,
        "lon": lon_profile,
        "lat": lat_profile,
    })

    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "ux": ux,
        "uy": uy,
        "length_km": length_km,
        "profile_df": profile_df,
    }


def project_station_to_profile(x, y, profile):
    """
    Project a station onto the profile line.

    Returns:
    along_dist_km: projected distance from profile start
    offset_km: perpendicular distance to profile line
    """
    vx = x - profile["x0"]
    vy = y - profile["y0"]

    along = vx * profile["ux"] + vy * profile["uy"]

    off_x = vx - along * profile["ux"]
    off_y = vy - along * profile["uy"]

    offset = np.sqrt(off_x ** 2 + off_y ** 2)

    return float(along), float(offset)


# ============================================================
# 4. Pure SVG drawing functions
# ============================================================

def svg_x(x, x_min, x_max, plot_x, plot_w):
    return plot_x + (x - x_min) / (x_max - x_min) * plot_w


def svg_y(y, y_min, y_max, plot_y, plot_h):
    return plot_y + plot_h - (y - y_min) / (y_max - y_min) * plot_h


def nice_ticks(max_value, n_ticks=6):
    """
    Generate simple axis ticks from 0 to max_value.
    """
    if max_value <= 0:
        return np.linspace(0, 1, n_ticks)

    raw_ticks = np.linspace(0, max_value, n_ticks)
    return raw_ticks


def polyline_points(x_values, y_values, sx, sy):
    """
    Convert data arrays to SVG polyline points.
    """
    pts = []

    for x, y in zip(x_values, y_values):
        pts.append(f"{sx(float(x)):.2f},{sy(float(y)):.2f}")

    return " ".join(pts)


def write_profile_svg(curve_df, obs_df, high_gate, out_svg):
    """
    Write Figure 7 as a pure SVG file.

    Style is designed to resemble a clean SCI profile figure:
    - no background grid
    - full black frame
    - bold axis labels
    - Standard IDW: orange-red dashed line
    - AACS-IDW: green solid line
    - observed station values: black dots
    - peak marker and explanatory annotations
    """
    width = 660
    height = 500

    margin_left = 90
    margin_right = 30
    margin_top = 45
    margin_bottom = 80

    plot_x = margin_left
    plot_y = margin_top
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    # Fixed axis ranges for the final Figure 7
    x_min = 0.0
    x_max = 300.0
    y_min = 0.0
    y_max = 50.0

    def sx(x):
        return svg_x(x, x_min, x_max, plot_x, plot_w)

    def sy(y):
        return svg_y(y, y_min, y_max, plot_y, plot_h)

    svg = []

    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    svg.append('<rect width="100%" height="100%" fill="white"/>')

    # Plot frame
    svg.append(
        f'<rect x="{plot_x}" y="{plot_y}" '
        f'width="{plot_w}" height="{plot_h}" '
        f'fill="white" stroke="black" stroke-width="1.5"/>'
    )

    # Axis ticks
    x_ticks = np.array([0, 50, 100, 150, 200, 250, 300], dtype=float)
    y_ticks = np.array([0, 10, 20, 30, 40, 50], dtype=float)

    # X ticks and labels
    for xt in x_ticks:
        x_pos = sx(xt)

        svg.append(
            f'<line x1="{x_pos:.2f}" y1="{plot_y + plot_h}" '
            f'x2="{x_pos:.2f}" y2="{plot_y + plot_h + 7}" '
            f'stroke="black" stroke-width="1.2"/>'
        )

        svg.append(
            f'<text x="{x_pos:.2f}" y="{plot_y + plot_h + 28}" '
            f'text-anchor="middle" font-family="Times New Roman" '
            f'font-size="15">{int(xt)}</text>'
        )

    # Minor x ticks every 25 km
    minor_x_ticks = np.arange(25, 300, 25)
    for xt in minor_x_ticks:
        if xt in x_ticks:
            continue
        x_pos = sx(xt)
        svg.append(
            f'<line x1="{x_pos:.2f}" y1="{plot_y + plot_h}" '
            f'x2="{x_pos:.2f}" y2="{plot_y + plot_h + 4}" '
            f'stroke="black" stroke-width="1.0"/>'
        )

    # Y ticks and labels
    for yt in y_ticks:
        y_pos = sy(yt)

        svg.append(
            f'<line x1="{plot_x}" y1="{y_pos:.2f}" '
            f'x2="{plot_x - 7}" y2="{y_pos:.2f}" '
            f'stroke="black" stroke-width="1.2"/>'
        )

        svg.append(
            f'<text x="{plot_x - 13}" y="{y_pos + 5:.2f}" '
            f'text-anchor="end" font-family="Times New Roman" '
            f'font-size="15">{int(yt)}</text>'
        )

    # Minor y ticks every 5 mm/h
    minor_y_ticks = np.arange(5, 50, 5)
    for yt in minor_y_ticks:
        if yt in y_ticks:
            continue
        y_pos = sy(yt)
        svg.append(
            f'<line x1="{plot_x}" y1="{y_pos:.2f}" '
            f'x2="{plot_x - 4}" y2="{y_pos:.2f}" '
            f'stroke="black" stroke-width="1.0"/>'
        )

    # Curves
    standard_points = polyline_points(
        curve_df["distance_km"],
        curve_df["standard_idw"],
        sx,
        sy
    )

    aacs_points = polyline_points(
        curve_df["distance_km"],
        curve_df["aacs_idw"],
        sx,
        sy
    )

    # AACS-IDW: green solid line
    svg.append(
        f'<polyline points="{aacs_points}" '
        f'fill="none" stroke="#45B39D" stroke-width="3.0"/>'
    )

    # Standard IDW: orange-red dashed line
    svg.append(
        f'<polyline points="{standard_points}" '
        f'fill="none" stroke="#FF7F66" stroke-width="2.8" '
        f'stroke-dasharray="13,10"/>'
    )

    # Observed station values
    if not obs_df.empty:
        for _, row in obs_df.iterrows():
            svg.append(
                f'<circle cx="{sx(row["distance_km"]):.2f}" '
                f'cy="{sy(row["value"]):.2f}" r="4.2" '
                f'fill="black" stroke="white" stroke-width="0.8"/>'
            )

    # Peak marker: use AACS-IDW maximum along the profile
    peak_idx = int(np.argmax(curve_df["aacs_idw"].to_numpy(dtype=float)))
    peak_x = float(curve_df.iloc[peak_idx]["distance_km"])
    peak_y = float(curve_df.iloc[peak_idx]["aacs_idw"])

    svg.append(
        f'<circle cx="{sx(peak_x):.2f}" cy="{sy(peak_y):.2f}" '
        f'r="6.0" fill="#E41A1C" stroke="white" stroke-width="1.0"/>'
    )

    # Legend, old-style top-left
    legend_x = plot_x + 20
    legend_y = plot_y + 25

    svg.append(
        f'<line x1="{legend_x}" y1="{legend_y}" '
        f'x2="{legend_x + 42}" y2="{legend_y}" '
        f'stroke="#45B39D" stroke-width="3.0"/>'
    )
    svg.append(
        f'<text x="{legend_x + 52}" y="{legend_y + 5}" '
        f'font-family="Times New Roman" font-size="15">'
        f'AACS-IDW</text>'
    )

    svg.append(
        f'<line x1="{legend_x}" y1="{legend_y + 25}" '
        f'x2="{legend_x + 42}" y2="{legend_y + 25}" '
        f'stroke="#FF7F66" stroke-width="2.8" stroke-dasharray="13,10"/>'
    )
    svg.append(
        f'<text x="{legend_x + 52}" y="{legend_y + 30}" '
        f'font-family="Times New Roman" font-size="15">'
        f'Standard IDW</text>'
    )

    svg.append(
        f'<circle cx="{legend_x + 21}" cy="{legend_y + 50}" r="4.2" '
        f'fill="black" stroke="white" stroke-width="0.8"/>'
    )
    svg.append(
        f'<text x="{legend_x + 52}" y="{legend_y + 55}" '
        f'font-family="Times New Roman" font-size="15">'
        f'Observed station values</text>'
    )

    # Axis labels
    svg.append(
        f'<text x="{plot_x + plot_w / 2}" y="{height - 28}" '
        f'text-anchor="middle" font-family="Times New Roman" '
        f'font-size="18" font-weight="bold">'
        f'Distance (km)</text>'
    )

    svg.append(
        f'<text x="30" y="{plot_y + plot_h / 2}" '
        f'text-anchor="middle" font-family="Times New Roman" '
        f'font-size="18" font-weight="bold" '
        f'transform="rotate(-90, 30, {plot_y + plot_h / 2})">'
        f'Interpolated rainfall (mm h'
        f'<tspan baseline-shift="super" font-size="12">−1</tspan>'
        f')</text>'
    )

    # Annotation: peak preserved
    text_x = sx(peak_x) - 20
    text_y = sy(peak_y) - 42

    svg.append(
        f'<text x="{text_x:.2f}" y="{text_y:.2f}" '
        f'text-anchor="middle" font-family="Times New Roman" '
        f'font-size="16" font-weight="bold">'
        f'Extreme center preserved</text>'
    )

    # Arrow from label to peak
    svg.append(
        f'<defs>'
        f'<marker id="arrow" markerWidth="10" markerHeight="10" '
        f'refX="8" refY="3" orient="auto" markerUnits="strokeWidth">'
        f'<path d="M0,0 L0,6 L9,3 z" fill="black"/>'
        f'</marker>'
        f'</defs>'
    )

    svg.append(
        f'<line x1="{text_x + 20:.2f}" y1="{text_y + 8:.2f}" '
        f'x2="{sx(peak_x):.2f}" y2="{sy(peak_y) - 8:.2f}" '
        f'stroke="black" stroke-width="1.2" marker-end="url(#arrow)"/>'
    )

    # Annotation: right far-field attenuation
    svg.append(
        f'<text x="{sx(235):.2f}" y="{sy(24):.2f}" '
        f'text-anchor="middle" font-family="Times New Roman" '
        f'font-size="15" font-weight="bold">'
        f'Far-field attenuation</text>'
    )

    svg.append(
        f'<line x1="{sx(220):.2f}" y1="{sy(23):.2f}" '
        f'x2="{sx(200):.2f}" y2="{sy(17):.2f}" '
        f'stroke="black" stroke-width="1.2" marker-end="url(#arrow)"/>'
    )

    svg.append("</svg>")

    out_svg.write_text("\n".join(svg), encoding="utf-8")


# ============================================================
# 5. Main workflow
# ============================================================

def main():
    print("=" * 70)
    print("Generate Figure 7: profile comparison")
    print("=" * 70)

    # --------------------------------------------------------
    # 5.1 Load data
    # --------------------------------------------------------
    df = load_time_slice(DATA_PATH, SELECTED_TIME)

    print(f"[INFO] Selected time: {SELECTED_TIME}")
    print(f"[INFO] Station count: {len(df)}")
    print(f"[INFO] Max rainfall: {df['value'].max():.3f} mm/h")
    print(f"[INFO] Mean rainfall: {df['value'].mean():.3f} mm/h")

    # --------------------------------------------------------
    # 5.2 AACS anomaly detection
    # --------------------------------------------------------
    diag = compute_aacs_anomaly_table(df)

    high_gate = float(diag["high_gate_threshold"].iloc[0])
    activated = diag[diag["is_activated_anomaly"]].copy()

    print(f"[INFO] High-value gate H: {high_gate:.3f} mm/h")
    print(f"[INFO] Activated anomaly count: {len(activated)}")

    if len(activated) > 0:
        print("[INFO] Activated anomalies:")

        for _, row in activated.iterrows():
            station_name = row["station_name"] if "station_name" in row else ""

            print(
                f"   -> {row['station_id']} {station_name} | "
                f"value={row['value']:.3f}, "
                f"score={row['local_anomaly_score']:.3f}, "
                f"R={row['adaptive_R_km']:.3f} km, "
                f"alpha={row['adaptive_alpha']:.3f}"
            )

    # --------------------------------------------------------
    # 5.3 Build local profile centered on the strongest activated anomaly
    # --------------------------------------------------------

    if len(activated) > 0:
        center_row = activated.sort_values("value", ascending=False).iloc[0]
    else:
        center_row = df.sort_values("value", ascending=False).iloc[0]

    center_x_km = float(center_row["x_km"])
    center_y_km = float(center_row["y_km"])
    center_lon = float(center_row["lon"])
    center_lat = float(center_row["lat"])
    center_name = center_row["station_name"] if "station_name" in center_row else ""
    center_value = float(center_row["value"])

    profile = build_centered_profile_points(
        center_x_km=center_x_km,
        center_y_km=center_y_km,
        length_km=LOCAL_PROFILE_LENGTH_KM,
        direction_deg=PROFILE_DIRECTION_DEG,
        step_km=PROFILE_STEP_KM
    )

    profile_df = profile["profile_df"].copy()

    print(f"[INFO] Profile centered on: {center_row['station_id']} {center_name}")
    print(f"[INFO] Center lon/lat: ({center_lon:.4f}, {center_lat:.4f})")
    print(f"[INFO] Center rainfall: {center_value:.3f} mm/h")
    print(f"[INFO] Profile direction: {PROFILE_DIRECTION_DEG:.1f} degrees")
    print(f"[INFO] Profile length: {profile['length_km']:.2f} km")
    print(f"[INFO] Extreme center distance: {profile['center_distance_km']:.2f} km")
    print(f"[INFO] Profile sample interval: {PROFILE_STEP_KM:.2f} km")
    print(f"[INFO] Profile sample count: {len(profile_df)}")

    # --------------------------------------------------------
    # 5.4 Predict Standard IDW and AACS-IDW along profile
    # --------------------------------------------------------
    x_src = df["x_km"].to_numpy(dtype=float)
    y_src = df["y_km"].to_numpy(dtype=float)
    z_src = df["value"].to_numpy(dtype=float)

    activated_mask = diag["is_activated_anomaly"].to_numpy(dtype=bool)
    adaptive_R = diag["adaptive_R_km"].to_numpy(dtype=float)
    adaptive_alpha = diag["adaptive_alpha"].to_numpy(dtype=float)

    standard_vals = []
    aacs_vals = []

    for _, row in profile_df.iterrows():
        xq = float(row["x_km"])
        yq = float(row["y_km"])

        standard_val = standard_idw_predict_one(
            xq,
            yq,
            x_src,
            y_src,
            z_src,
            p=P_IDW
        )

        aacs_val = aacs_idw_predict_one(
            xq,
            yq,
            x_src,
            y_src,
            z_src,
            activated_mask=activated_mask,
            adaptive_R=adaptive_R,
            adaptive_alpha=adaptive_alpha,
            p=P_IDW,
            core_ratio=AACS_CORE_RATIO
        )

        standard_vals.append(standard_val)
        aacs_vals.append(aacs_val)

    curve_df = profile_df.copy()
    curve_df["standard_idw"] = standard_vals
    curve_df["aacs_idw"] = aacs_vals
    curve_df["difference_standard_minus_aacs"] = (
        curve_df["standard_idw"] - curve_df["aacs_idw"]
    )

    # --------------------------------------------------------
    # 5.5 Project observed stations onto the profile
    # --------------------------------------------------------
    obs_records = []

    for _, row in df.iterrows():
        along, offset = project_station_to_profile(
            float(row["x_km"]),
            float(row["y_km"]),
            profile
        )

        if (0.0 <= along <= profile["length_km"]) and (offset <= OBS_BUFFER_KM):
            obs_records.append({
                "station_id": row["station_id"],
                "station_name": row["station_name"] if "station_name" in row else "",
                "lon": row["lon"],
                "lat": row["lat"],
                "value": row["value"],
                "distance_km": along,
                "offset_km": offset,
            })

    obs_df = pd.DataFrame(obs_records)

    if not obs_df.empty:
        obs_df = obs_df.sort_values("distance_km").reset_index(drop=True)

    print(
        f"[INFO] Observed stations within "
        f"{OBS_BUFFER_KM:.1f} km profile buffer: {len(obs_df)}"
    )

    # --------------------------------------------------------
    # 5.6 Save CSV outputs
    # --------------------------------------------------------
    curve_csv = OUT_TAB_DIR / "figure7_profile_curves.csv"
    obs_csv = OUT_TAB_DIR / "figure7_profile_observed_stations.csv"
    sample_csv = OUT_TAB_DIR / "figure7_profile_sample_points.csv"

    curve_df.to_csv(curve_csv, index=False, encoding="utf-8-sig")
    obs_df.to_csv(obs_csv, index=False, encoding="utf-8-sig")
    profile_df.to_csv(sample_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved profile curves: {curve_csv}")
    print(f"[INFO] Saved observed stations: {obs_csv}")
    print(f"[INFO] Saved profile sample points: {sample_csv}")

    # --------------------------------------------------------
    # 5.7 Write Figure 7 as SVG
    # --------------------------------------------------------
    fig_svg = OUT_FIG_DIR / "figure7_profile_comparison.svg"

    write_profile_svg(
        curve_df=curve_df,
        obs_df=obs_df,
        high_gate=high_gate,
        out_svg=fig_svg
    )

    print(f"[INFO] Saved Figure 7 SVG: {fig_svg}")

    print("\n[OK] Figure 7 profile comparison completed.")


if __name__ == "__main__":
    main()