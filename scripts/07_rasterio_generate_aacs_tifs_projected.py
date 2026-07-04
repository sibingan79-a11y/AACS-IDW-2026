# -*- coding: utf-8 -*-
import time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.features import geometry_mask
from scipy.spatial import cKDTree
from shapely.geometry import Point


# ============================================================
# 1. User settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_CSV = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"

# 改成你的粤港澳行政区划 shp
BND_SHP_PATH = r"D:\Users\China\PycharmProjects\pythonProject1\牛眼效应小论文\反距离插值自动化流程\数据\粤港澳行政区划\粤港澳行政区划.shp"

OUT_DIR = PROJECT_ROOT / "outputs" / "arcgis_tif_projected"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECT_TIME = "2025-09-24 20:00:00"

# 输出坐标系：WGS 84 / UTM zone 49N，单位为 m
TARGET_CRS = "EPSG:32649"

# 论文图用 5 km 足够稳定；想更细可改成 2000，但先别贪
CELL_SIZE_M = 500

NODATA_VAL = -9999.0
BLOCK_SIZE = 512

POWER = 2.0
SEARCH_POINTS = None  # None = 使用全部站点

# AACS-IDW 参数
K_LOCAL = 5
T_ANOMALY = 2.0
HIGH_QUANTILE = 0.80
LAMBDA_SCALE = 2.5
ALPHA_MIN = 0.6
ETA = 0.5
CORE_RATIO = 0.5
HIGH_THRESHOLD_FIXED = 5.0


# ============================================================
# 2. AACS-IDW functions
# ============================================================

def robust_mad(values, eps=1e-12):
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return 1.4826 * mad + eps


def detect_local_high_anomalies(coords_m, values, k=5, T=2.0, high_quantile=0.80):
    coords_m = np.asarray(coords_m, dtype=float)
    values = np.asarray(values, dtype=float)

    n = len(values)
    k_eff = min(k, n - 1)

    tree = cKDTree(coords_m)
    dists, idxs = tree.query(coords_m, k=k_eff + 1)

    is_anomaly = np.zeros(n, dtype=bool)
    scores = np.zeros(n, dtype=float)
    kth_dist = np.zeros(n, dtype=float)
    local_median = np.zeros(n, dtype=float)
    local_scale = np.zeros(n, dtype=float)

    high_threshold = float(np.quantile(values, high_quantile))

    for i in range(n):
        neighbor_idx = idxs[i][1:]
        neighbor_values = values[neighbor_idx]

        med_i = np.median(neighbor_values)
        scale_i = robust_mad(neighbor_values)

        score_i = max(0.0, (values[i] - med_i) / scale_i)

        scores[i] = score_i
        kth_dist[i] = dists[i][-1]
        local_median[i] = med_i
        local_scale[i] = scale_i

        is_anomaly[i] = (score_i > T) and (values[i] >= high_threshold)

    return is_anomaly, scores, kth_dist, local_median, local_scale, high_threshold


def compute_adaptive_params(scores, kth_dist_m, is_anomaly):
    scores = np.asarray(scores, dtype=float)
    kth_dist_m = np.asarray(kth_dist_m, dtype=float)

    R_m = np.full_like(scores, np.inf, dtype=float)
    alpha = np.ones_like(scores, dtype=float)

    R_m[is_anomaly] = LAMBDA_SCALE * kth_dist_m[is_anomaly]

    alpha[is_anomaly] = ALPHA_MIN + (1.0 - ALPHA_MIN) * np.exp(
        -ETA * (scores[is_anomaly] - T_ANOMALY)
    )

    alpha = np.clip(alpha, ALPHA_MIN, 1.0)

    return R_m, alpha


def smooth_compact_kernel(u, core_ratio=0.5):
    u = np.asarray(u, dtype=float)
    K = np.zeros_like(u, dtype=float)

    core_mask = (u >= 0.0) & (u <= core_ratio)
    K[core_mask] = 1.0

    decay_mask = (u > core_ratio) & (u < 1.0)
    s = (u[decay_mask] - core_ratio) / (1.0 - core_ratio)
    K[decay_mask] = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3

    return K


def compute_standard_and_aacs_block(grid_points_m, tree, known_values, is_anomaly, R_m, alpha):
    n_stations = len(known_values)
    k_search = n_stations if SEARCH_POINTS is None else min(SEARCH_POINTS, n_stations)

    dist, idx = tree.query(grid_points_m, k=k_search)

    if k_search == 1:
        dist = dist[:, None]
        idx = idx[:, None]

    dist = np.maximum(dist, 1e-12)

    base_w = 1.0 / (dist ** POWER)

    pred_std = np.sum(base_w * known_values[idx], axis=1) / np.sum(base_w, axis=1)

    w_aacs = base_w.copy()
    neighbor_is_anomaly = is_anomaly[idx]

    if np.any(neighbor_is_anomaly):
        R_neighbor = R_m[idx]
        alpha_neighbor = alpha[idx]

        u = dist / (R_neighbor + 1e-12)
        K = smooth_compact_kernel(u, core_ratio=CORE_RATIO)

        u_clip = np.minimum(u, 1.0)
        P = alpha_neighbor + (1.0 - alpha_neighbor) * (1.0 - u_clip) ** 2

        w_new = base_w * K * P
        w_aacs[neighbor_is_anomaly] = w_new[neighbor_is_anomaly]

    sum_w = np.sum(w_aacs, axis=1)
    sum_w[sum_w == 0] = 1e-12

    pred_aacs = np.sum(w_aacs * known_values[idx], axis=1) / sum_w

    return pred_std, pred_aacs


# ============================================================
# 3. Main
# ============================================================

def main():
    print("=" * 70)
    print("Generate projected GeoTIFFs: Standard IDW and AACS-IDW")
    print("=" * 70)

    start_time = time.time()

    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing processed CSV: {DATA_CSV}")

    if not Path(BND_SHP_PATH).exists():
        raise FileNotFoundError(f"Missing boundary shapefile: {BND_SHP_PATH}")

    df = pd.read_csv(DATA_CSV)
    df["time"] = pd.to_datetime(df["time"])

    selected_time = pd.to_datetime(SELECT_TIME)
    slice_df = df[df["time"] == selected_time].copy()
    slice_df = slice_df.sort_values("station_id").reset_index(drop=True)

    if slice_df.empty:
        raise ValueError(f"No data found for selected time: {selected_time}")

    print(f"[INFO] Selected time: {selected_time}")
    print(f"[INFO] Station count: {len(slice_df)}")
    print(f"[INFO] Max rainfall: {slice_df['value'].max():.3f} mm/h")
    print(f"[INFO] Mean rainfall: {slice_df['value'].mean():.3f} mm/h")

    # Boundary in projected CRS
    bnd_gdf = gpd.read_file(BND_SHP_PATH).to_crs(TARGET_CRS)

    minx, miny, maxx, maxy = bnd_gdf.total_bounds

    # 加一点缓冲，避免边界贴边
    buffer_m = CELL_SIZE_M * 2
    minx -= buffer_m
    miny -= buffer_m
    maxx += buffer_m
    maxy += buffer_m

    width = int(np.ceil((maxx - minx) / CELL_SIZE_M))
    height = int(np.ceil((maxy - miny) / CELL_SIZE_M))

    transform = from_origin(minx, maxy, CELL_SIZE_M, CELL_SIZE_M)

    print(f"[INFO] Target CRS: {TARGET_CRS}")
    print(f"[INFO] Cell size: {CELL_SIZE_M} m")
    print(f"[INFO] Output raster size: {width} x {height}")
    print(f"[INFO] Total pixels: {width * height:,}")

    if width * height > 5_000_000:
        raise RuntimeError(
            "Output raster is too large. Increase CELL_SIZE_M, e.g., 10000."
        )

    # Stations in projected CRS
    geometry = [Point(xy) for xy in zip(slice_df["lon"], slice_df["lat"])]
    pts_gdf = gpd.GeoDataFrame(slice_df, geometry=geometry, crs="EPSG:4326").to_crs(TARGET_CRS)

    known_points = np.vstack((pts_gdf.geometry.x, pts_gdf.geometry.y)).T
    known_values = pts_gdf["value"].to_numpy(dtype=float)

    tree = cKDTree(known_points)

    print("[INFO] Detecting activated anomalies...")
    (
        is_anomaly,
        scores,
        kth_dist_m,
        local_median,
        local_scale,
        high_threshold,
    ) = detect_local_high_anomalies(
        coords_m=known_points,
        values=known_values,
        k=K_LOCAL,
        T=T_ANOMALY,
        high_quantile=HIGH_QUANTILE,
    )

    R_m, alpha = compute_adaptive_params(scores, kth_dist_m, is_anomaly)

    background_threshold = float(np.mean(known_values[~is_anomaly]))

    print(f"[INFO] Activated anomalies: {int(np.sum(is_anomaly))}")
    print(f"[INFO] High-value gate threshold: {high_threshold:.3f}")
    print(f"[INFO] Background threshold: {background_threshold:.3f}")

    for idx in np.where(is_anomaly)[0]:
        print(
            f"   -> {pts_gdf.loc[idx, 'station_id']} {pts_gdf.loc[idx, 'station_name']} | "
            f"value={known_values[idx]:.3f}, "
            f"score={scores[idx]:.3f}, "
            f"R={R_m[idx] / 1000:.3f} km, "
            f"alpha={alpha[idx]:.3f}"
        )

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA_VAL,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    out_standard = OUT_DIR / "standard_idw_20250924_2000.tif"
    out_aacs = OUT_DIR / "aacs_idw_20250924_2000.tif"
    out_diff = OUT_DIR / "difference_standard_minus_aacs_20250924_2000.tif"
    out_mask_std_bg = OUT_DIR / "high_mask_standard_background_20250924_2000.tif"
    out_mask_aacs_bg = OUT_DIR / "high_mask_aacs_background_20250924_2000.tif"
    out_mask_std_5mm = OUT_DIR / "high_mask_standard_5mm_20250924_2000.tif"
    out_mask_aacs_5mm = OUT_DIR / "high_mask_aacs_5mm_20250924_2000.tif"

    print("[INFO] Starting block-wise calculation...")

    with rasterio.open(out_standard, "w", **profile) as dst_std, \
         rasterio.open(out_aacs, "w", **profile) as dst_aacs, \
         rasterio.open(out_diff, "w", **profile) as dst_diff, \
         rasterio.open(out_mask_std_bg, "w", **profile) as dst_mstd_bg, \
         rasterio.open(out_mask_aacs_bg, "w", **profile) as dst_maacs_bg, \
         rasterio.open(out_mask_std_5mm, "w", **profile) as dst_mstd_5, \
         rasterio.open(out_mask_aacs_5mm, "w", **profile) as dst_maacs_5:

        for row_start in range(0, height, BLOCK_SIZE):
            for col_start in range(0, width, BLOCK_SIZE):
                h = min(BLOCK_SIZE, height - row_start)
                w = min(BLOCK_SIZE, width - col_start)

                window = Window(col_start, row_start, w, h)

                cols, rows = np.meshgrid(
                    np.arange(col_start, col_start + w),
                    np.arange(row_start, row_start + h)
                )

                xs = minx + (cols + 0.5) * CELL_SIZE_M
                ys = maxy - (rows + 0.5) * CELL_SIZE_M
                grid_points = np.column_stack([xs.ravel(), ys.ravel()])

                pred_std, pred_aacs = compute_standard_and_aacs_block(
                    grid_points_m=grid_points,
                    tree=tree,
                    known_values=known_values,
                    is_anomaly=is_anomaly,
                    R_m=R_m,
                    alpha=alpha,
                )

                block_std = pred_std.reshape((h, w)).astype("float32")
                block_aacs = pred_aacs.reshape((h, w)).astype("float32")
                block_diff = (block_std - block_aacs).astype("float32")

                block_mstd_bg = (block_std >= background_threshold).astype("float32")
                block_maacs_bg = (block_aacs >= background_threshold).astype("float32")
                block_mstd_5 = (block_std >= HIGH_THRESHOLD_FIXED).astype("float32")
                block_maacs_5 = (block_aacs >= HIGH_THRESHOLD_FIXED).astype("float32")

                win_transform = rasterio.windows.transform(window, transform)

                outside_mask = geometry_mask(
                    bnd_gdf.geometry,
                    transform=win_transform,
                    invert=False,
                    out_shape=(h, w)
                )

                for arr in [
                    block_std, block_aacs, block_diff,
                    block_mstd_bg, block_maacs_bg,
                    block_mstd_5, block_maacs_5
                ]:
                    arr[outside_mask] = NODATA_VAL

                dst_std.write(block_std, 1, window=window)
                dst_aacs.write(block_aacs, 1, window=window)
                dst_diff.write(block_diff, 1, window=window)
                dst_mstd_bg.write(block_mstd_bg, 1, window=window)
                dst_maacs_bg.write(block_maacs_bg, 1, window=window)
                dst_mstd_5.write(block_mstd_5, 1, window=window)
                dst_maacs_5.write(block_maacs_5, 1, window=window)

            print(f"   -> processed rows {row_start + h} / {height}")

    # Export station and anomaly shapefiles
    station_out = OUT_DIR / "stations_20250924_2000.shp"
    anomaly_out = OUT_DIR / "anomalies_20250924_2000.shp"

    pts_export = pts_gdf.copy()
    pts_export["StationID"] = pts_export["station_id"].astype(str)
    pts_export["Name"] = pts_export["station_name"].astype(str)
    pts_export["Rain_mm"] = known_values
    pts_export["IsAnom"] = is_anomaly.astype(int)
    pts_export["Score"] = scores
    pts_export["R_km"] = R_m / 1000.0
    pts_export["Alpha"] = alpha
    pts_export.loc[pts_export["IsAnom"] == 0, "R_km"] = np.nan

    keep_cols = ["StationID", "Name", "Rain_mm", "IsAnom", "Score", "R_km", "Alpha", "geometry"]
    pts_export[keep_cols].to_file(station_out, driver="ESRI Shapefile", encoding="gbk")

    anomaly_export = pts_export[pts_export["IsAnom"] == 1].copy()
    anomaly_export[keep_cols].to_file(anomaly_out, driver="ESRI Shapefile", encoding="gbk")

    metadata_path = OUT_DIR / "rasterio_projected_export_metadata.txt"
    metadata = [
        "Projected Rasterio AACS-IDW export metadata",
        "=" * 60,
        f"Selected time: {selected_time}",
        f"Target CRS: {TARGET_CRS}",
        f"Cell size: {CELL_SIZE_M} m",
        f"Raster size: {width} x {height}",
        f"Activated anomalies: {int(np.sum(is_anomaly))}",
        f"High-value gate threshold: {high_threshold}",
        f"Background threshold: {background_threshold}",
        "",
        "AACS-IDW parameters:",
        f"POWER: {POWER}",
        f"K_LOCAL: {K_LOCAL}",
        f"T_ANOMALY: {T_ANOMALY}",
        f"HIGH_QUANTILE: {HIGH_QUANTILE}",
        f"LAMBDA_SCALE: {LAMBDA_SCALE}",
        f"ALPHA_MIN: {ALPHA_MIN}",
        f"ETA: {ETA}",
        f"CORE_RATIO: {CORE_RATIO}",
        "",
        "Output rasters:",
        str(out_standard),
        str(out_aacs),
        str(out_diff),
        str(out_mask_std_bg),
        str(out_mask_aacs_bg),
        str(out_mask_std_5mm),
        str(out_mask_aacs_5mm),
        "",
        "Output shapefiles:",
        str(station_out),
        str(anomaly_out),
    ]
    metadata_path.write_text("\n".join(metadata), encoding="utf-8")

    elapsed = time.time() - start_time

    print("\n[OK] Projected GeoTIFF export completed.")
    print(f"[OK] Cost time: {elapsed:.2f} seconds")
    print("\nOutput folder:")
    print(OUT_DIR)

    print("\nMain rasters:")
    print(out_standard)
    print(out_aacs)
    print(out_diff)

    print("\nStation layers:")
    print(station_out)
    print(anomaly_out)

    print("\nMetadata:")
    print(metadata_path)


if __name__ == "__main__":
    main()