import sys
from pathlib import Path
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.data_io import load_processed_rainfall, get_time_slice, dataframe_to_arrays
from src.grid import create_regular_grid
from src.aacs_idw import aacs_idw_predict, standard_idw_predict


FINAL_PARAMS = {
    "p": 2.0,
    "k": 5,
    "T": 2.0,
    "high_quantile": 0.80,
    "lambda_scale": 2.5,
    "alpha_min": 0.6,
    "eta": 0.5,
    "core_ratio": 0.5,
}


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def interpolate_color(c1, c2, t):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3))


def value_to_color(value, vmin, vmax):
    """
    Simple white-blue-yellow-red color ramp.
    """
    if vmax <= vmin:
        return "#ffffff"

    x = (value - vmin) / (vmax - vmin)
    x = max(0.0, min(1.0, float(x)))

    anchors = [
        (0.00, (255, 255, 255)),
        (0.20, (198, 219, 239)),
        (0.40, (107, 174, 214)),
        (0.60, (254, 217, 118)),
        (0.80, (253, 141, 60)),
        (1.00, (177, 0, 38)),
    ]

    for i in range(len(anchors) - 1):
        x0, c0 = anchors[i]
        x1, c1 = anchors[i + 1]
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return rgb_to_hex(interpolate_color(c0, c1, t))

    return rgb_to_hex(anchors[-1][1])


def make_transform(x_min, x_max, y_min, y_max, panel_x, panel_y, panel_w):
    """
    Preserve spatial aspect ratio.
    """
    data_w = x_max - x_min
    data_h = y_max - y_min
    panel_h = panel_w * data_h / data_w

    scale = panel_w / data_w

    def tx(x):
        return panel_x + (x - x_min) * scale

    def ty(y):
        return panel_y + panel_h - (y - y_min) * scale

    return tx, ty, scale, panel_h


def triangle_points(cx, cy, r):
    return f"{cx},{cy-r} {cx-r},{cy+r} {cx+r},{cy+r}"


def draw_grid_rects(svg_parts, grid_x, grid_y, pred_grid, tx, ty, scale, resolution_km, vmin, vmax):
    ny, nx = pred_grid.shape
    cell = resolution_km * scale + 0.2

    for iy in range(ny):
        for ix in range(nx):
            x = grid_x[iy, ix]
            y = grid_y[iy, ix]
            v = pred_grid[iy, ix]

            color = value_to_color(v, vmin, vmax)

            x_svg = tx(x - resolution_km / 2.0)
            y_svg = ty(y + resolution_km / 2.0)

            svg_parts.append(
                f'<rect x="{x_svg:.2f}" y="{y_svg:.2f}" '
                f'width="{cell:.2f}" height="{cell:.2f}" '
                f'fill="{color}" stroke="none"/>'
            )


def draw_station_layers(svg_parts, coords_km, diag, tx, ty, scale, show_radius=True):
    is_anomaly = diag["is_anomaly"]
    anomaly_idx = np.where(is_anomaly)[0]

    # Normal station points
    for x, y in coords_km:
        svg_parts.append(
            f'<circle cx="{tx(x):.2f}" cy="{ty(y):.2f}" r="2.2" '
            f'fill="white" stroke="black" stroke-width="0.8"/>'
        )

    # Adaptive influence radii
    if show_radius:
        for idx in anomaly_idx:
            x, y = coords_km[idx]
            r = float(diag["R_i"][idx]) * scale
            svg_parts.append(
                f'<circle cx="{tx(x):.2f}" cy="{ty(y):.2f}" r="{r:.2f}" '
                f'fill="none" stroke="black" stroke-width="1.0" '
                f'stroke-dasharray="5,4" opacity="0.75"/>'
            )

    # Activated anomalies
    for idx in anomaly_idx:
        x, y = coords_km[idx]
        cx = tx(x)
        cy = ty(y)
        pts = triangle_points(cx, cy, 6)
        svg_parts.append(
            f'<polygon points="{pts}" fill="black" stroke="white" stroke-width="0.8"/>'
        )


def draw_panel_frame(svg_parts, x, y, w, h, title):
    svg_parts.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="none" stroke="black" stroke-width="1.0"/>'
    )
    svg_parts.append(
        f'<text x="{x + w / 2:.2f}" y="{y - 14:.2f}" '
        f'text-anchor="middle" font-size="16" font-family="Arial">{title}</text>'
    )


def draw_colorbar(svg_parts, x, y, w, h, vmin, vmax):
    n = 120
    for i in range(n):
        t0 = i / n
        value = vmin + t0 * (vmax - vmin)
        color = value_to_color(value, vmin, vmax)
        yy = y + h - (i + 1) * h / n
        svg_parts.append(
            f'<rect x="{x:.2f}" y="{yy:.2f}" width="{w:.2f}" height="{h / n + 0.2:.2f}" '
            f'fill="{color}" stroke="none"/>'
        )

    svg_parts.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="none" stroke="black" stroke-width="0.8"/>'
    )

    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        val = vmin + frac * (vmax - vmin)
        yy = y + h - frac * h
        svg_parts.append(
            f'<line x1="{x+w:.2f}" y1="{yy:.2f}" x2="{x+w+6:.2f}" y2="{yy:.2f}" '
            f'stroke="black" stroke-width="0.8"/>'
        )
        svg_parts.append(
            f'<text x="{x+w+10:.2f}" y="{yy+4:.2f}" '
            f'font-size="11" font-family="Arial">{val:.1f}</text>'
        )

    svg_parts.append(
        f'<text x="{x + w / 2:.2f}" y="{y - 10:.2f}" '
        f'text-anchor="middle" font-size="12" font-family="Arial">mm/h</text>'
    )


def draw_legend(svg_parts, x, y):
    svg_parts.append(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="white" '
        f'stroke="black" stroke-width="0.8"/>'
    )
    svg_parts.append(
        f'<text x="{x+12:.2f}" y="{y+4:.2f}" font-size="12" font-family="Arial">Stations</text>'
    )

    pts = triangle_points(x, y + 22, 6)
    svg_parts.append(
        f'<polygon points="{pts}" fill="black" stroke="white" stroke-width="0.8"/>'
    )
    svg_parts.append(
        f'<text x="{x+12:.2f}" y="{y+26:.2f}" font-size="12" font-family="Arial">Activated anomalies</text>'
    )

    svg_parts.append(
        f'<line x1="{x-6:.2f}" y1="{y+46:.2f}" x2="{x+8:.2f}" y2="{y+46:.2f}" '
        f'stroke="black" stroke-width="1.0" stroke-dasharray="5,4"/>'
    )
    svg_parts.append(
        f'<text x="{x+12:.2f}" y="{y+50:.2f}" font-size="12" font-family="Arial">Adaptive influence radius</text>'
    )


def main():
    print("=" * 60)
    print("Generate spatial interpolation maps as SVG")
    print("=" * 60)

    df = load_processed_rainfall()

    idx_max = df["value"].idxmax()
    test_time = df.loc[idx_max, "time"]

    print("Selected time:", test_time)

    slice_df = get_time_slice(df, test_time)
    coords_km, values = dataframe_to_arrays(slice_df)

    grid_resolution_km = 5.0

    grid_x, grid_y, grid_points = create_regular_grid(
        coords_km=coords_km,
        resolution_km=grid_resolution_km,
        buffer_km=20.0,
    )

    print("Running Standard IDW prediction...")
    pred_std = standard_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        p=2.0,
    ).reshape(grid_x.shape)

    print("Running AACS-IDW prediction...")
    pred_aacs, diag = aacs_idw_predict(
        train_coords_km=coords_km,
        train_values=values,
        pred_coords_km=grid_points,
        return_diagnostics=True,
        **FINAL_PARAMS,
    )
    pred_aacs = pred_aacs.reshape(grid_x.shape)

    print("Detected anomalies:")
    anomaly_idx = np.where(diag["is_anomaly"])[0]
    for idx in anomaly_idx:
        print(
            slice_df.loc[idx, "station_id"],
            slice_df.loc[idx, "station_name"],
            "value =", values[idx],
            "score =", round(float(diag["scores"][idx]), 3),
            "R_km =", round(float(diag["R_i"][idx]), 3),
            "alpha =", round(float(diag["alpha_i"][idx]), 3),
        )

    # Shared extent
    x_min = float(grid_x.min() - grid_resolution_km / 2)
    x_max = float(grid_x.max() + grid_resolution_km / 2)
    y_min = float(grid_y.min() - grid_resolution_km / 2)
    y_max = float(grid_y.max() + grid_resolution_km / 2)

    vmin = 0.0
    vmax = max(float(values.max()), float(pred_std.max()), float(pred_aacs.max()))

    panel_w = 560
    panel_gap = 60
    left_x = 70
    top_y = 80

    tx1, ty1, scale, panel_h = make_transform(x_min, x_max, y_min, y_max, left_x, top_y, panel_w)
    right_x = left_x + panel_w + panel_gap
    tx2, ty2, _, _ = make_transform(x_min, x_max, y_min, y_max, right_x, top_y, panel_w)

    svg_w = int(right_x + panel_w + 150)
    svg_h = int(top_y + panel_h + 130)

    svg_parts = []
    svg_parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}">'
    )
    svg_parts.append('<rect width="100%" height="100%" fill="white"/>')

    svg_parts.append(
        f'<text x="{svg_w/2:.2f}" y="32" text-anchor="middle" '
        f'font-size="18" font-family="Arial">Spatial rainfall interpolation at 2025-09-24 20:00</text>'
    )

    # Left panel: Standard IDW
    draw_grid_rects(svg_parts, grid_x, grid_y, pred_std, tx1, ty1, scale, grid_resolution_km, vmin, vmax)
    draw_station_layers(svg_parts, coords_km, diag, tx1, ty1, scale, show_radius=False)
    draw_panel_frame(svg_parts, left_x, top_y, panel_w, panel_h, "(a) Standard IDW")

    # Right panel: AACS-IDW
    draw_grid_rects(svg_parts, grid_x, grid_y, pred_aacs, tx2, ty2, scale, grid_resolution_km, vmin, vmax)
    draw_station_layers(svg_parts, coords_km, diag, tx2, ty2, scale, show_radius=True)
    draw_panel_frame(svg_parts, right_x, top_y, panel_w, panel_h, "(b) AACS-IDW")

    # Colorbar and legend
    cbar_x = right_x + panel_w + 35
    cbar_y = top_y
    cbar_h = panel_h
    draw_colorbar(svg_parts, cbar_x, cbar_y, 18, cbar_h, vmin, vmax)

    draw_legend(svg_parts, left_x, top_y + panel_h + 45)

    svg_parts.append("</svg>")

    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    svg_path = out_dir / "fig6_standard_vs_aacs_maps.svg"
    svg_path.write_text("\n".join(svg_parts), encoding="utf-8")

    npz_path = out_dir / "fig6_prediction_grids.npz"
    np.savez(
        npz_path,
        grid_x=grid_x,
        grid_y=grid_y,
        pred_std=pred_std,
        pred_aacs=pred_aacs,
        values=values,
        coords_km=coords_km,
    )

    print("\nSaved SVG figure:")
    print(svg_path)

    print("\nSaved prediction grids:")
    print(npz_path)

    print("\nOpen the SVG file with Chrome, Edge, Illustrator, Inkscape, or Word.")
    print("SVG map generation completed.")


if __name__ == "__main__":
    main()