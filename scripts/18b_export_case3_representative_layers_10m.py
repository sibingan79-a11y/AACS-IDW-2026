# -*- coding: utf-8 -*-
"""
Export high-resolution ArcGIS-ready layers for Figure 8:
Representative Meuse zinc sparse-sampling validation.

Difference from scripts/18_export_case3_representative_layers.py:
- This version does NOT simply rasterize the original 40 m meuse_grid predictions.
- It reconstructs Standard IDW and AACS-IDW on a finer regular grid.
- Default output resolution: 20 m.
- Outputs are saved to:
  outputs/case3_meuse_zinc/arcgis_layers_1m/

Inputs:
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_train_points.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_validation_points.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_activated_anomalies.csv
- outputs/tables/case3_meuse_zinc_sparse_samples.csv
- meuse_dataset/meuse_area.csv
- meuse_dataset/meuse_riv.csv

Outputs:
- case3_standard_idw_zinc_1m.tif
- case3_aacs_idw_zinc_1m.tif
- case3_difference_standard_minus_aacs_1m.tif
- case3_high_mask_standard_background_1m.tif
- case3_high_mask_aacs_background_1m.tif
- case3_standard_high_domain_1m.shp
- case3_aacs_high_domain_1m.shp
- case3_train_points.shp
- case3_validation_points.shp
- case3_activated_anomalies.shp
- meuse_area_boundary.shp
- meuse_river.shp
- case3_export_metadata_1m.txt

CRS:
- EPSG:28992, Amersfoort / RD New.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.features import shapes
except ImportError as exc:
    raise ImportError(
        "This script requires rasterio. Install it in your py310 environment first."
    ) from exc

try:
    import geopandas as gpd
    from shapely.geometry import Point, LineString, Polygon, shape
    from shapely.prepared import prep
except ImportError as exc:
    raise ImportError(
        "This script requires geopandas and shapely. Install them in your py310 environment first."
    ) from exc


# ============================================================
# 0. Paths and constants
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE3_DIR = PROJECT_ROOT / "outputs" / "case3_meuse_zinc"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
MEUSE_DIR = PROJECT_ROOT / "meuse_dataset"

TRAIN_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_train_points.csv"
VALIDATION_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_validation_points.csv"
ACTIVATED_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_activated_anomalies.csv"
SPARSE_SAMPLES_PATH = TABLE_DIR / "case3_meuse_zinc_sparse_samples.csv"

MEUSE_AREA_PATH = MEUSE_DIR / "meuse_area.csv"
MEUSE_RIVER_PATH = MEUSE_DIR / "meuse_riv.csv"

OUT_DIR = CASE3_DIR / "arcgis_layers_1m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CRS_EPSG = "EPSG:28992"

REPRESENTATIVE_REPEAT_ID = 12

VARIABLE = "zinc"

# Fine output resolution.
# If 20 m is still too blocky, change this to 10.0 and rerun.
FINE_CELL_SIZE_M = 20.0

NODATA_FLOAT = -9999.0
NODATA_INT = 255

# IDW / AACS-IDW parameters, same as rainfall experiment.
P_IDW = 2.0
AACS_CORE_RATIO = 0.5


# ============================================================
# 1. Utility functions
# ============================================================

def check_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def find_xy_columns(df: pd.DataFrame):
    cols_lower = {str(c).lower(): c for c in df.columns}

    if "x" in cols_lower and "y" in cols_lower:
        return cols_lower["x"], cols_lower["y"]

    if "lon" in cols_lower and "lat" in cols_lower:
        return cols_lower["lon"], cols_lower["lat"]

    if "longitude" in cols_lower and "latitude" in cols_lower:
        return cols_lower["longitude"], cols_lower["latitude"]

    if "0" in cols_lower and "1" in cols_lower:
        return cols_lower["0"], cols_lower["1"]

    numeric_cols = []
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() >= max(2, int(0.8 * len(df))):
            numeric_cols.append(col)

    if len(numeric_cols) >= 2:
        return numeric_cols[0], numeric_cols[1]

    raise ValueError(f"Could not find x/y columns. Available columns: {list(df.columns)}")


def load_background_threshold():
    check_file(SPARSE_SAMPLES_PATH)

    df = pd.read_csv(SPARSE_SAMPLES_PATH)

    if "repeat_id" not in df.columns:
        raise ValueError("case3_meuse_zinc_sparse_samples.csv must contain repeat_id.")

    row = df[df["repeat_id"] == REPRESENTATIVE_REPEAT_ID]

    if row.empty:
        raise ValueError(
            f"repeat_id={REPRESENTATIVE_REPEAT_ID} not found in {SPARSE_SAMPLES_PATH}"
        )

    required_cols = [
        "background_threshold",
        "high_gate_H",
        "activated_anomaly_count",
        "train_count",
        "validation_count",
    ]

    for col in required_cols:
        if col not in row.columns:
            raise ValueError(f"case3_meuse_zinc_sparse_samples.csv must contain {col}.")

    return {
        "background_threshold": float(row["background_threshold"].iloc[0]),
        "high_gate_H": float(row["high_gate_H"].iloc[0]),
        "activated_anomaly_count": int(row["activated_anomaly_count"].iloc[0]),
        "train_count": int(row["train_count"].iloc[0]),
        "validation_count": int(row["validation_count"].iloc[0]),
    }


def load_area_polygon():
    check_file(MEUSE_AREA_PATH)

    df = pd.read_csv(MEUSE_AREA_PATH)
    x_col, y_col = find_xy_columns(df)

    coords = [
        (float(x), float(y))
        for x, y in zip(df[x_col], df[y_col])
    ]

    if len(coords) < 3:
        raise ValueError("meuse_area.csv must contain at least three coordinate points.")

    if coords[0] != coords[-1]:
        coords.append(coords[0])

    poly = Polygon(coords)

    if not poly.is_valid:
        poly = poly.buffer(0)

    return poly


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


def predict_points(query_xy_m, diag_df, method_key):
    """
    Predict at query points.

    query_xy_m:
        coordinates in meters, EPSG:28992.

    diag_df:
        representative training points exported by script 17.
        Must contain x, y, zinc, is_activated_anomaly, adaptive_R_km, adaptive_alpha.
    """
    query_xy_m = np.asarray(query_xy_m, dtype=float)

    x_col, y_col = find_xy_columns(diag_df)

    source_xy_m = diag_df[[x_col, y_col]].to_numpy(dtype=float)
    source_z = diag_df[VARIABLE].to_numpy(dtype=float)

    # Use km for distances because adaptive_R_km is in km.
    query_xy_km = query_xy_m / 1000.0
    source_xy_km = source_xy_m / 1000.0

    diff = query_xy_km[:, None, :] - source_xy_km[None, :, :]
    d = np.sqrt(np.sum(diff ** 2, axis=2))

    exact_mask = d < 1e-12

    d_safe = np.maximum(d, 1e-12)
    base_w = 1.0 / np.power(d_safe, P_IDW)

    if method_key == "standard":
        w = base_w

    elif method_key == "aacs":
        w = base_w.copy()

        activated = diag_df["is_activated_anomaly"].astype(bool).to_numpy()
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

    sum_w = np.sum(w, axis=1)
    pred = np.sum(w * source_z[None, :], axis=1) / sum_w

    if np.any(exact_mask):
        exact_rows = np.where(np.any(exact_mask, axis=1))[0]

        for r in exact_rows:
            source_idx = np.where(exact_mask[r])[0][0]
            pred[r] = source_z[source_idx]

    return pred


def create_fine_grid(area_polygon, cell_size_m):
    minx, miny, maxx, maxy = area_polygon.bounds

    x_centers = np.arange(
        minx + cell_size_m / 2.0,
        maxx,
        cell_size_m
    )

    y_centers_asc = np.arange(
        miny + cell_size_m / 2.0,
        maxy,
        cell_size_m
    )

    y_centers_desc = y_centers_asc[::-1]

    n_cols = len(x_centers)
    n_rows = len(y_centers_desc)

    x_mat, y_mat = np.meshgrid(x_centers, y_centers_desc)

    valid_mask = np.zeros((n_rows, n_cols), dtype=bool)

    prepared_poly = prep(area_polygon)

    for r in range(n_rows):
        for c in range(n_cols):
            pt = Point(float(x_mat[r, c]), float(y_mat[r, c]))
            valid_mask[r, c] = prepared_poly.covers(pt)

    west = float(x_centers.min()) - cell_size_m / 2.0
    north = float(y_centers_desc.max()) + cell_size_m / 2.0

    transform = from_origin(west, north, cell_size_m, cell_size_m)

    return {
        "x_mat": x_mat,
        "y_mat": y_mat,
        "valid_mask": valid_mask,
        "transform": transform,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "cell_size_m": cell_size_m,
    }


def fill_prediction_array(grid_info, pred_values):
    arr = np.full(
        (grid_info["n_rows"], grid_info["n_cols"]),
        NODATA_FLOAT,
        dtype=np.float32,
    )

    valid_mask = grid_info["valid_mask"]
    arr[valid_mask] = pred_values.astype(np.float32)

    return arr


def write_float_geotiff(path: Path, arr: np.ndarray, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="float32",
        crs=CRS_EPSG,
        transform=transform,
        nodata=NODATA_FLOAT,
        compress="lzw",
    ) as dst:
        dst.write(arr.astype(np.float32), 1)


def write_uint8_geotiff(path: Path, arr: np.ndarray, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs=CRS_EPSG,
        transform=transform,
        nodata=NODATA_INT,
        compress="lzw",
    ) as dst:
        dst.write(arr.astype(np.uint8), 1)


def make_high_mask(arr: np.ndarray, threshold: float):
    valid = arr != NODATA_FLOAT

    mask = np.full(arr.shape, NODATA_INT, dtype=np.uint8)
    mask[valid] = 0
    mask[valid & (arr >= threshold)] = 1

    return mask


def export_mask_polygon(mask_tif_path: Path, out_shp_path: Path, label: str):
    with rasterio.open(mask_tif_path) as src:
        mask_arr = src.read(1)
        transform = src.transform
        crs = src.crs

        valid_high = mask_arr == 1
        geoms = []

        for geom, value in shapes(mask_arr, mask=valid_high, transform=transform):
            if int(value) == 1:
                geoms.append(shape(geom))

    if not geoms:
        print(f"[WARN] No high-domain polygons found for: {mask_tif_path}")
        return None

    gdf = gpd.GeoDataFrame(
        {
            "domain": [label] * len(geoms),
            "value": [1] * len(geoms),
        },
        geometry=geoms,
        crs=crs,
    )

    gdf.to_file(out_shp_path, driver="ESRI Shapefile", encoding="utf-8")
    return out_shp_path


def export_point_shp(csv_path: Path, out_path: Path, layer_type: str):
    df = pd.read_csv(csv_path)

    if df.empty:
        print(f"[WARN] Empty point file skipped: {csv_path}")
        return None

    x_col, y_col = find_xy_columns(df)

    geometry = [
        Point(float(x), float(y))
        for x, y in zip(df[x_col], df[y_col])
    ]

    gdf = gpd.GeoDataFrame(df.copy(), geometry=geometry, crs=CRS_EPSG)

    rename_map = {
        "sample_id": "sid",
        "zinc": "zinc",
        "local_median": "loc_med",
        "local_scale": "loc_scl",
        "local_anomaly_score": "score",
        "high_gate_H": "H",
        "adaptive_R_km": "R_km",
        "adaptive_alpha": "alpha",
        "is_activated_anomaly": "act",
        "kth_neighbor_dist_km": "kth_dist",
    }

    for old, new in rename_map.items():
        if old in gdf.columns:
            gdf = gdf.rename(columns={old: new})

    gdf["layer"] = layer_type

    gdf.to_file(out_path, driver="ESRI Shapefile", encoding="utf-8")
    return out_path


def export_area_boundary(area_polygon):
    gdf = gpd.GeoDataFrame(
        {"name": ["Meuse area"]},
        geometry=[area_polygon],
        crs=CRS_EPSG,
    )

    out_path = OUT_DIR / "meuse_area_boundary.shp"
    gdf.to_file(out_path, driver="ESRI Shapefile", encoding="utf-8")
    return out_path


def export_river_line():
    if not MEUSE_RIVER_PATH.exists():
        print(f"[WARN] Meuse river file not found, skipped: {MEUSE_RIVER_PATH}")
        return None

    df = pd.read_csv(MEUSE_RIVER_PATH)
    x_col, y_col = find_xy_columns(df)

    coords = [
        (float(x), float(y))
        for x, y in zip(df[x_col], df[y_col])
    ]

    if len(coords) < 2:
        print(f"[WARN] Not enough river points: {MEUSE_RIVER_PATH}")
        return None

    line = LineString(coords)

    gdf = gpd.GeoDataFrame(
        {"name": ["Meuse river"]},
        geometry=[line],
        crs=CRS_EPSG,
    )

    out_path = OUT_DIR / "meuse_river.shp"
    gdf.to_file(out_path, driver="ESRI Shapefile", encoding="utf-8")
    return out_path


# ============================================================
# 2. Main workflow
# ============================================================

def main():
    print("=" * 92)
    print("Export Case 3 Meuse zinc high-resolution ArcGIS layers")
    print("=" * 92)

    required_files = [
        TRAIN_POINTS_PATH,
        VALIDATION_POINTS_PATH,
        ACTIVATED_POINTS_PATH,
        SPARSE_SAMPLES_PATH,
        MEUSE_AREA_PATH,
    ]

    for path in required_files:
        check_file(path)

    meta = load_background_threshold()
    background_threshold = meta["background_threshold"]
    high_gate_H = meta["high_gate_H"]

    print(f"[INFO] Representative repeat_id: {REPRESENTATIVE_REPEAT_ID}")
    print(f"[INFO] Output cell size: {FINE_CELL_SIZE_M:.1f} m")
    print(f"[INFO] Background threshold: {background_threshold:.6f} mg/kg")
    print(f"[INFO] High-value gate H: {high_gate_H:.6f} mg/kg")
    print(f"[INFO] Training points: {meta['train_count']}")
    print(f"[INFO] Validation points: {meta['validation_count']}")
    print(f"[INFO] Activated anomalies: {meta['activated_anomaly_count']}")

    train_df = pd.read_csv(TRAIN_POINTS_PATH)

    required_train_cols = [
        VARIABLE,
        "is_activated_anomaly",
        "adaptive_R_km",
        "adaptive_alpha",
    ]

    for col in required_train_cols:
        if col not in train_df.columns:
            raise ValueError(f"Representative train points must contain column: {col}")

    area_polygon = load_area_polygon()

    grid_info = create_fine_grid(
        area_polygon=area_polygon,
        cell_size_m=FINE_CELL_SIZE_M,
    )

    valid_mask = grid_info["valid_mask"]

    query_xy_m = np.column_stack([
        grid_info["x_mat"][valid_mask],
        grid_info["y_mat"][valid_mask],
    ])

    print(f"[INFO] Fine raster shape: ({grid_info['n_rows']}, {grid_info['n_cols']})")
    print(f"[INFO] Valid cells inside Meuse area: {query_xy_m.shape[0]}")
    print("[INFO] Predicting Standard IDW on fine grid...")

    standard_pred = predict_points(
        query_xy_m=query_xy_m,
        diag_df=train_df,
        method_key="standard",
    )

    print("[INFO] Predicting AACS-IDW on fine grid...")

    aacs_pred = predict_points(
        query_xy_m=query_xy_m,
        diag_df=train_df,
        method_key="aacs",
    )

    diff_pred = standard_pred - aacs_pred

    standard_arr = fill_prediction_array(grid_info, standard_pred)
    aacs_arr = fill_prediction_array(grid_info, aacs_pred)
    diff_arr = fill_prediction_array(grid_info, diff_pred)

    transform = grid_info["transform"]

    standard_tif = OUT_DIR / "case3_standard_idw_zinc_1m.tif"
    aacs_tif = OUT_DIR / "case3_aacs_idw_zinc_1m.tif"
    diff_tif = OUT_DIR / "case3_difference_standard_minus_aacs_1m.tif"

    write_float_geotiff(standard_tif, standard_arr, transform)
    write_float_geotiff(aacs_tif, aacs_arr, transform)
    write_float_geotiff(diff_tif, diff_arr, transform)

    print(f"[INFO] Wrote raster: {standard_tif}")
    print(f"[INFO] Wrote raster: {aacs_tif}")
    print(f"[INFO] Wrote raster: {diff_tif}")

    standard_mask = make_high_mask(standard_arr, background_threshold)
    aacs_mask = make_high_mask(aacs_arr, background_threshold)

    standard_mask_tif = OUT_DIR / "case3_high_mask_standard_background_1m.tif"
    aacs_mask_tif = OUT_DIR / "case3_high_mask_aacs_background_1m.tif"

    write_uint8_geotiff(standard_mask_tif, standard_mask, transform)
    write_uint8_geotiff(aacs_mask_tif, aacs_mask, transform)

    print(f"[INFO] Wrote high mask: {standard_mask_tif}")
    print(f"[INFO] Wrote high mask: {aacs_mask_tif}")

    standard_poly = OUT_DIR / "case3_standard_high_domain_1m.shp"
    aacs_poly = OUT_DIR / "case3_aacs_high_domain_1m.shp"

    export_mask_polygon(standard_mask_tif, standard_poly, "Standard")
    export_mask_polygon(aacs_mask_tif, aacs_poly, "AACS")

    print(f"[INFO] Wrote high-domain polygon: {standard_poly}")
    print(f"[INFO] Wrote high-domain polygon: {aacs_poly}")

    train_shp = OUT_DIR / "case3_train_points.shp"
    validation_shp = OUT_DIR / "case3_validation_points.shp"
    activated_shp = OUT_DIR / "case3_activated_anomalies.shp"

    export_point_shp(TRAIN_POINTS_PATH, train_shp, "train")
    export_point_shp(VALIDATION_POINTS_PATH, validation_shp, "validation")
    export_point_shp(ACTIVATED_POINTS_PATH, activated_shp, "activated")

    area_path = export_area_boundary(area_polygon)
    river_path = export_river_line()

    print(f"[INFO] Wrote point shapefile: {train_shp}")
    print(f"[INFO] Wrote point shapefile: {validation_shp}")
    print(f"[INFO] Wrote point shapefile: {activated_shp}")
    print(f"[INFO] Wrote Meuse area boundary: {area_path}")

    if river_path:
        print(f"[INFO] Wrote Meuse river: {river_path}")

    valid_standard = standard_arr[standard_arr != NODATA_FLOAT]
    valid_aacs = aacs_arr[aacs_arr != NODATA_FLOAT]
    valid_diff = diff_arr[diff_arr != NODATA_FLOAT]

    metadata_path = OUT_DIR / "case3_export_metadata_1m.txt"

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("Case 3 Meuse zinc high-resolution ArcGIS export\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Representative repeat_id: {REPRESENTATIVE_REPEAT_ID}\n")
        f.write(f"CRS: {CRS_EPSG} / Amersfoort RD New\n")
        f.write(f"Fine output cell size: {FINE_CELL_SIZE_M:.3f} m\n")
        f.write(f"Training points: {meta['train_count']}\n")
        f.write(f"Validation points: {meta['validation_count']}\n")
        f.write(f"Activated anomalies: {meta['activated_anomaly_count']}\n")
        f.write(f"High-value gate H: {high_gate_H:.6f} mg/kg\n")
        f.write(f"Background threshold for high-domain masks: {background_threshold:.6f} mg/kg\n")
        f.write(f"Fine raster shape: ({grid_info['n_rows']}, {grid_info['n_cols']})\n")
        f.write(f"Valid cells inside Meuse area: {query_xy_m.shape[0]}\n\n")

        f.write("Raster value ranges:\n")
        f.write(f"Standard IDW zinc: min={valid_standard.min():.6f}, max={valid_standard.max():.6f}\n")
        f.write(f"AACS-IDW zinc: min={valid_aacs.min():.6f}, max={valid_aacs.max():.6f}\n")
        f.write(f"Standard minus AACS: min={valid_diff.min():.6f}, max={valid_diff.max():.6f}\n\n")

        f.write("Recommended Figure 8 panels:\n")
        f.write("(a) case3_standard_idw_zinc_1m.tif\n")
        f.write("(b) case3_aacs_idw_zinc_1m.tif\n")
        f.write("(c) case3_difference_standard_minus_aacs_1m.tif\n")
        f.write("(d) case3_standard_high_domain_1m.shp + case3_aacs_high_domain_1m.shp overlay\n\n")

        f.write("Suggested symbology:\n")
        f.write("- Standard/AACS zinc rasters: same color ramp and same class breaks.\n")
        f.write("- Difference raster: diverging ramp centered at 0 if negative values exist.\n")
        f.write("- Standard high domain: red solid outline, no fill.\n")
        f.write("- AACS high domain: blue dashed outline, no fill.\n")
        f.write("- Training points: black small circles.\n")
        f.write("- Activated anomalies: red triangles or stars.\n")

    print(f"[INFO] Wrote metadata: {metadata_path}")

    print("\n" + "=" * 92)
    print("DONE")
    print("=" * 92)
    print(f"All high-resolution ArcGIS-ready layers are saved in:\n{OUT_DIR}")

    print("\nKey files for Figure 8:")
    print(f"(a) Standard IDW: {standard_tif}")
    print(f"(b) AACS-IDW: {aacs_tif}")
    print(f"(c) Difference: {diff_tif}")
    print(f"(d) Standard high-domain polygon: {standard_poly}")
    print(f"(d) AACS high-domain polygon: {aacs_poly}")
    print(f"Training points: {train_shp}")
    print(f"Activated anomalies: {activated_shp}")


if __name__ == "__main__":
    main()