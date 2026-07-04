import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle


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


def add_station_layers(ax, coords_km, diag=None, show_radius=True):
    ax.scatter(
        coords_km[:, 0],
        coords_km[:, 1],
        s=18,
        marker="o",
        facecolors="white",
        edgecolors="black",
        linewidths=0.5,
        label="Stations",
        zorder=3,
    )

    if diag is not None:
        anomaly_idx = np.where(diag["is_anomaly"])[0]

        if len(anomaly_idx) > 0:
            ax.scatter(
                coords_km[anomaly_idx, 0],
                coords_km[anomaly_idx, 1],
                s=65,
                marker="^",
                facecolors="white",
                edgecolors="black",
                linewidths=0.8,
                label="Activated anomalies",
                zorder=4,
            )

            if show_radius:
                for idx in anomaly_idx:
                    circle = Circle(
                        xy=(coords_km[idx, 0], coords_km[idx, 1]),
                        radius=float(diag["R_i"][idx]),
                        fill=False,
                        linestyle="--",
                        linewidth=0.8,
                        edgecolor="black",
                        alpha=0.7,
                    )
                    ax.add_patch(circle)


def main():
    print("=" * 60)
    print("Generate spatial interpolation maps")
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

    vmax = max(float(values.max()), float(pred_std.max()), float(pred_aacs.max()))
    levels = np.linspace(0, vmax, 16)

    print("Creating figure...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    im0 = axes[0].pcolormesh(grid_x, grid_y, pred_std, shading="auto")
    add_station_layers(axes[0], coords_km, diag=diag, show_radius=False)
    axes[0].set_title("(a) Standard IDW")
    axes[0].set_xlabel("Projected X (km)")
    axes[0].set_ylabel("Projected Y (km)")
    axes[0].set_aspect("equal", adjustable="box")

    im1 = axes[1].pcolormesh(grid_x, grid_y, pred_aacs, shading="auto")
    add_station_layers(axes[1], coords_km, diag=diag, show_radius=True)
    axes[1].set_title("(b) AACS-IDW")
    axes[1].set_xlabel("Projected X (km)")
    axes[1].set_ylabel("Projected Y (km)")
    axes[1].set_aspect("equal", adjustable="box")

    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper right", fontsize=8)

    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.86)
    cbar.set_label("Rainfall intensity (mm/h)")

    fig.suptitle("Spatial rainfall interpolation at 2025-09-24 20:00", fontsize=12)

    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    png_path = out_dir / "fig6_standard_vs_aacs_maps.png"

    print("Saving PNG...")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved figure:")
    print(png_path)

    print("\nMap generation completed.")


if __name__ == "__main__":
    main()