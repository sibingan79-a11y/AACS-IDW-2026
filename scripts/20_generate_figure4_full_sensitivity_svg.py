# -*- coding: utf-8 -*-
"""
Figure 4 (revised): Full lambda-eta sensitivity figure with six panels
No Matplotlib is used. The figure is written directly as SVG.

Inputs
------
1. outputs/tables/fig5_lambda_eta_sensitivity.csv
2. outputs/tables/fig5_standard_idw_baseline.csv
3. outputs/tables/reviewer3_comment1_lambda_eta_morphology_grid.csv

Output
------
outputs/figures/figure4_lambda_eta_sensitivity_full.svg

Run from repository root
------------------------
python scripts/20_generate_figure4_full_sensitivity_svg.py
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 0. Paths and parameters
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ACCURACY_CSV = TABLE_DIR / "fig5_lambda_eta_sensitivity.csv"
BASELINE_CSV = TABLE_DIR / "fig5_standard_idw_baseline.csv"
MORPHOLOGY_CSV = TABLE_DIR / "reviewer3_comment1_lambda_eta_morphology_grid.csv"

OUT_SVG = FIG_DIR / "figure4_lambda_eta_sensitivity_full.svg"

LAMBDA_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0]
ETA_VALUES = [0.25, 0.50, 0.75, 1.00, 1.50]

SELECTED_LAMBDA = 2.5
SELECTED_ETA = 0.5


# ============================================================
# 1. Utilities
# ============================================================

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")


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
    values = np.asarray(values, dtype=float)
    v_min = float(np.min(values))
    v_max = float(np.max(values))

    if abs(v_max - v_min) < 1e-12:
        pad = max(abs(v_min) * 0.05, 0.05)
        return v_min - pad, v_max + pad

    pad = (v_max - v_min) * pad_ratio
    return v_min - pad, v_max + pad


def format_tick(value):
    abs_value = abs(value)
    if abs_value >= 1000:
        return f"{value:.0f}"
    if abs_value >= 100:
        return f"{value:.1f}"
    if abs_value >= 10:
        return f"{value:.2f}"
    return f"{value:.3f}"


def add_text(svg, x, y, text, size=12, weight="normal",
             anchor="start", fill="black", rotate=None):
    transform = ""
    if rotate is not None:
        transform = f' transform="rotate({rotate}, {x}, {y})"'
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-family="Times New Roman" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}"{transform}>{text}</text>'
    )


# ============================================================
# 2. Data loading
# ============================================================

def load_data():
    require_file(ACCURACY_CSV)
    require_file(BASELINE_CSV)
    require_file(MORPHOLOGY_CSV)

    accuracy_df = pd.read_csv(ACCURACY_CSV)
    baseline_df = pd.read_csv(BASELINE_CSV)
    morph_df = pd.read_csv(MORPHOLOGY_CSV)

    if baseline_df.empty:
        raise ValueError("Baseline CSV is empty.")

    baseline = baseline_df.iloc[0].to_dict()

    accuracy_df = accuracy_df.sort_values(["eta", "lambda_scale"]).reset_index(drop=True)
    morph_df = morph_df.sort_values(["eta", "lambda_scale"]).reset_index(drop=True)

    return accuracy_df, baseline, morph_df


# ============================================================
# 3. Panel drawing
# ============================================================

def draw_panel(
    svg,
    panel_label,
    metric_name,
    y_label,
    data_df,
    colors,
    plot_x,
    plot_y,
    plot_w,
    plot_h,
    y_min,
    y_max,
    baseline_value=None,
    baseline_label=None,
    show_legend=False,
):
    x_min = min(LAMBDA_VALUES)
    x_max = max(LAMBDA_VALUES)

    def sx(x):
        return svg_x(x, x_min, x_max, plot_x, plot_w)

    def sy(y):
        return svg_y(y, y_min, y_max, plot_y, plot_h)

    # Frame
    svg.append(
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" '
        f'fill="white" stroke="black" stroke-width="1.2"/>'
    )

    add_text(svg, plot_x, plot_y - 12, panel_label, size=15, weight="bold")

    # Y ticks and grid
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
        add_text(
            svg,
            plot_x - 8,
            y_pos + 4,
            format_tick(yt),
            size=11,
            anchor="end",
        )

    # X ticks
    for xt in LAMBDA_VALUES:
        x_pos = sx(xt)
        svg.append(
            f'<line x1="{x_pos:.2f}" y1="{plot_y + plot_h}" '
            f'x2="{x_pos:.2f}" y2="{plot_y + plot_h + 5}" '
            f'stroke="black" stroke-width="1.0"/>'
        )
        add_text(
            svg,
            x_pos,
            plot_y + plot_h + 20,
            f"{xt:.1f}",
            size=11,
            anchor="middle",
        )

    # Optional baseline
    if baseline_value is not None:
        yb = sy(float(baseline_value))
        svg.append(
            f'<line x1="{plot_x}" y1="{yb:.2f}" '
            f'x2="{plot_x + plot_w}" y2="{yb:.2f}" '
            f'stroke="#777777" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )
        if baseline_label:
            add_text(
                svg,
                plot_x + plot_w - 3,
                yb - 5,
                baseline_label,
                size=10,
                anchor="end",
                fill="#555555",
            )

    # Curves by eta
    for eta in ETA_VALUES:
        sub = (
            data_df[data_df["eta"].round(2) == round(eta, 2)]
            .sort_values("lambda_scale")
            .reset_index(drop=True)
        )
        x_vals = sub["lambda_scale"].to_numpy(dtype=float)
        y_vals = sub[metric_name].to_numpy(dtype=float)

        color = colors[eta]
        pts = polyline_points(x_vals, y_vals, sx, sy)

        svg.append(
            f'<polyline points="{pts}" fill="none" '
            f'stroke="{color}" stroke-width="1.9"/>'
        )

        for x_val, y_val in zip(x_vals, y_vals):
            svg.append(
                f'<circle cx="{sx(x_val):.2f}" cy="{sy(y_val):.2f}" '
                f'r="3.2" fill="{color}" stroke="white" stroke-width="0.8"/>'
            )

    # Selected marker
    selected_row = data_df[
        (np.isclose(data_df["lambda_scale"], SELECTED_LAMBDA))
        & (np.isclose(data_df["eta"], SELECTED_ETA))
    ]

    if not selected_row.empty:
        selected_y = float(selected_row[metric_name].iloc[0])

        svg.append(
            f'<circle cx="{sx(SELECTED_LAMBDA):.2f}" cy="{sy(selected_y):.2f}" '
            f'r="5.8" fill="none" stroke="black" stroke-width="2.0"/>'
        )
        add_text(
            svg,
            sx(SELECTED_LAMBDA) + 8,
            sy(selected_y) - 8,
            "Selected",
            size=10,
        )

    # Axis labels
    add_text(
        svg,
        plot_x + plot_w / 2,
        plot_y + plot_h + 42,
        "lambda",
        size=13,
        weight="bold",
        anchor="middle",
    )
    add_text(
        svg,
        plot_x - 52,
        plot_y + plot_h / 2,
        y_label,
        size=13,
        weight="bold",
        anchor="middle",
        rotate=-90,
    )

    # Legend
    if show_legend:
        legend_x = plot_x + plot_w - 118
        legend_y = plot_y + 16
        legend_h = 26 + len(ETA_VALUES) * 18 + 22

        svg.append(
            f'<rect x="{legend_x}" y="{legend_y}" width="110" height="{legend_h}" '
            f'fill="white" stroke="#999999" stroke-width="0.8" opacity="0.97"/>'
        )
        add_text(svg, legend_x + 10, legend_y + 16, "eta", size=11, weight="bold")

        for idx, eta in enumerate(ETA_VALUES):
            y_item = legend_y + 32 + idx * 18
            color = colors[eta]

            svg.append(
                f'<line x1="{legend_x + 10}" y1="{y_item}" '
                f'x2="{legend_x + 35}" y2="{y_item}" '
                f'stroke="{color}" stroke-width="1.9"/>'
            )
            svg.append(
                f'<circle cx="{legend_x + 22.5}" cy="{y_item}" r="2.8" '
                f'fill="{color}" stroke="white" stroke-width="0.6"/>'
            )
            add_text(svg, legend_x + 42, y_item + 4, f"{eta:.2f}", size=10)

        y_item = legend_y + 32 + len(ETA_VALUES) * 18
        svg.append(
            f'<circle cx="{legend_x + 22.5}" cy="{y_item}" r="4.8" '
            f'fill="none" stroke="black" stroke-width="1.5"/>'
        )
        add_text(svg, legend_x + 42, y_item + 4, "Selected", size=10)


# ============================================================
# 4. SVG writer
# ============================================================

def write_svg(accuracy_df, baseline, morph_df, out_svg):
    width = 980
    height = 1120

    panel_w = 360
    panel_h = 220

    left_x = 105
    right_x = 545
    row1_y = 65
    row2_y = 390
    row3_y = 715

    colors = {
        0.25: "#1F77B4",
        0.50: "#2CA02C",
        0.75: "#FF7F0E",
        1.00: "#9467BD",
        1.50: "#D62728",
    }

    rmse_values = list(accuracy_df["rmse"].values) + [float(baseline["rmse"])]
    mae_values = list(accuracy_df["mae"].values) + [float(baseline["mae"])]
    comp_values = list(morph_df["component_area_km2"].values)
    leak_area_values = list(morph_df["far_field_leakage_area_km2"].values)
    leak_ratio_values = list(morph_df["leakage_ratio"].values)
    peak_values = list(morph_df["peak_preservation_ratio"].values)

    rmse_min, rmse_max = nice_axis_limits(rmse_values, pad_ratio=0.15)
    mae_min, mae_max = nice_axis_limits(mae_values, pad_ratio=0.15)
    comp_min, comp_max = nice_axis_limits(comp_values, pad_ratio=0.08)
    leak_area_min, leak_area_max = nice_axis_limits(leak_area_values, pad_ratio=0.08)
    leak_ratio_min, leak_ratio_max = nice_axis_limits(leak_ratio_values, pad_ratio=0.10)
    peak_min, peak_max = nice_axis_limits(peak_values, pad_ratio=0.25)

    svg = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    )
    svg.append('<rect width="100%" height="100%" fill="white"/>')

    # Row 1
    draw_panel(
        svg, "(a)", "rmse", "Time-mean RMSE",
        accuracy_df, colors,
        left_x, row1_y, panel_w, panel_h,
        rmse_min, rmse_max,
        baseline_value=baseline["rmse"],
        baseline_label="Standard IDW",
        show_legend=False,
    )

    draw_panel(
        svg, "(b)", "mae", "Time-mean MAE",
        accuracy_df, colors,
        right_x, row1_y, panel_w, panel_h,
        mae_min, mae_max,
        baseline_value=baseline["mae"],
        baseline_label="Standard IDW",
        show_legend=True,
    )

    # Row 2
    draw_panel(
        svg, "(c)", "component_area_km2", "Component area (km²)",
        morph_df, colors,
        left_x, row2_y, panel_w, panel_h,
        comp_min, comp_max,
        baseline_value=None,
        baseline_label=None,
        show_legend=False,
    )

    draw_panel(
        svg, "(d)", "far_field_leakage_area_km2", "Far-field leakage area (km²)",
        morph_df, colors,
        right_x, row2_y, panel_w, panel_h,
        leak_area_min, leak_area_max,
        baseline_value=None,
        baseline_label=None,
        show_legend=False,
    )

    # Row 3
    draw_panel(
        svg, "(e)", "leakage_ratio", "Leakage ratio",
        morph_df, colors,
        left_x, row3_y, panel_w, panel_h,
        leak_ratio_min, leak_ratio_max,
        baseline_value=None,
        baseline_label=None,
        show_legend=False,
    )

    draw_panel(
        svg, "(f)", "peak_preservation_ratio", "Peak-preservation ratio",
        morph_df, colors,
        right_x, row3_y, panel_w, panel_h,
        peak_min, peak_max,
        baseline_value=None,
        baseline_label=None,
        show_legend=False,
    )

    # Footer notes
    footer_y1 = 1030
    footer_y2 = 1050
    footer_y3 = 1070

    add_text(
        svg,
        width / 2,
        footer_y1,
        "Accuracy metrics in (a) and (b) were obtained by LOOCV over all rainfall time slices.",
        size=11,
        anchor="middle",
    )
    add_text(
        svg,
        width / 2,
        footer_y2,
        "Morphology metrics in (c)-(f) were evaluated for the representative rainfall case at 20:00 on 24 September 2025.",
        size=11,
        anchor="middle",
    )
    add_text(
        svg,
        width / 2,
        footer_y3,
        "Fixed parameters: p = 2.0, k = 5, T = 2.0, q = 0.80, alpha_min = 0.6, c = 0.5. Selected setting: lambda = 2.5, eta = 0.5.",
        size=11,
        anchor="middle",
    )

    svg.append("</svg>")
    out_svg.write_text("\n".join(svg), encoding="utf-8")


# ============================================================
# 5. Main
# ============================================================

def main():
    print("=" * 80)
    print("Figure 4 (revised): full lambda-eta sensitivity figure")
    print("=" * 80)

    accuracy_df, baseline, morph_df = load_data()

    print(f"[INFO] Accuracy table rows  : {len(accuracy_df)}")
    print(f"[INFO] Morphology table rows: {len(morph_df)}")
    print(f"[INFO] Output SVG          : {OUT_SVG}")

    write_svg(accuracy_df, baseline, morph_df, OUT_SVG)

    print("[OK] SVG figure written successfully.")


if __name__ == "__main__":
    main()