# -*- coding: utf-8 -*-
"""
Export ArcGIS-ready layers for Figure 8:
Representative Meuse zinc sparse-sampling validation.

This script uses the representative repeat exported by:
    scripts/17_case3_meuse_zinc_sparse_validation.py

Inputs:
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_grid_predictions.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_train_points.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_validation_points.csv
- outputs/case3_meuse_zinc/case3_meuse_zinc_representative_activated_anomalies.csv
- outputs/tables/case3_meuse_zinc_sparse_samples.csv
- meuse_dataset/meuse_area.csv
- meuse_dataset/meuse_riv.csv

Outputs:
- outputs/case3_meuse_zinc/arcgis_layers/case3_standard_idw_zinc.tif
- outputs/case3_meuse_zinc/arcgis_layers/case3_aacs_idw_zinc.tif
- outputs/case3_meuse_zinc/arcgis_layers/case3_difference_standard_minus_aacs.tif
- outputs/case3_meuse_zinc/arcgis_layers/case3_high_mask_standard_background.tif
- outputs/case3_meuse_zinc/arcgis_layers/case3_high_mask_aacs_background.tif
- outputs/case3_meuse_zinc/arcgis_layers/case3_train_points.shp
- outputs/case3_meuse_zinc/arcgis_layers/case3_validation_points.shp
- outputs/case3_meuse_zinc/arcgis_layers/case3_activated_anomalies.shp
- outputs/case3_meuse_zinc/arcgis_layers/case3_standard_high_domain.shp
- outputs/case3_meuse_zinc/arcgis_layers/case3_aacs_high_domain.shp
- outputs/case3_meuse_zinc/arcgis_layers/meuse_area_boundary.shp
- outputs/case3_meuse_zinc/arcgis_layers/meuse_river.shp
- outputs/case3_meuse_zinc/arcgis_layers/case3_export_metadata.txt

CRS:
- Meuse coordinates are exported using EPSG:28992, Amersfoort / RD New.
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

GRID_PRED_PATH = CASE3_DIR / "case3_meuse_zinc_representative_grid_predictions.csv"
TRAIN_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_train_points.csv"
VALIDATION_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_validation_points.csv"
ACTIVATED_POINTS_PATH = CASE3_DIR / "case3_meuse_zinc_representative_activated_anomalies.csv"

SPARSE_SAMPLES_PATH = TABLE_DIR / "case3_meuse_zinc_sparse_samples.csv"

MEUSE_AREA_PATH = MEUSE_DIR / "meuse_area.csv"
MEUSE_RIVER_PATH = MEUSE_DIR / "meuse_riv.csv"

OUT_DIR = CASE3_DIR / "arcgis_layers"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Meuse data uses Dutch RD New coordinates.
CRS_EPSG = "EPSG:28992"

# Representative repeat selected by script 17
REPRESENTATIVE_REPEAT_ID = 12

NODATA_FLOAT = -9999.0
NODATA_INT = 255


# ============================================================
# 1. Utility functions
# ============================================================

def check_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def find_xy_columns(df: pd.DataFrame):
    """
    Find x and y columns robustly.

    Supported formats:
    - x, y
    - X, Y
    - lon, lat
    - 0, 1
    - first two numeric columns
    """
    cols_lower = {str(c).lower(): c for c in df.columns}

    if "x" in cols_lower and "y" in cols_lower:
        return cols_lower["x"], cols_lower["y"]

    if "lon" in cols_lower and "lat" in cols_lower:
        return cols_lower["lon"], cols_lower["lat"]

    if "longitude" in cols_lower and "latitude" in cols_lower:
        return cols_lower["longitude"], cols_lower["latitude"]

    if "0" in cols_lower and "1" in cols_lower:
        return cols_lower["0"], cols_lower["1"]

    # Fallback: use the first two numeric columns
    numeric_cols = []
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() >= max(2, int(0.8 * len(df))):
            numeric_cols.append(col)

    if len(numeric_cols) >= 2:
        return numeric_cols[0], numeric_cols[1]

    raise ValueError(f"Could not find x/y columns. Available columns: {list(df.columns)}")


def build_raster_array(grid_df: pd.DataFrame, value_col: str):
    """
    Convert regular Meuse grid point table to a raster array.

    The Meuse grid points are interpreted as cell centers.
    Raster rows are ordered from north to south.
    """
    if value_col not in grid_df.columns:
        raise ValueError(f"Column '{value_col}' not found in grid predictions.")

    x_col, y_col = find_xy_columns(grid_df)

    xs = np.sort(grid_df[x_col].unique())
    ys_asc = np.sort(grid_df[y_col].unique())
    ys_desc = ys_asc[::-1]

    if len(xs) < 2 or len(ys_asc) < 2:
        raise ValueError("Grid must have at least two unique x and y coordinates.")

    dx = float(np.median(np.diff(xs)))
    dy = float(np.median(np.diff(ys_asc)))

    if not np.isclose(dx, dy):
        warnings.warn(
            f"Grid cell width and height differ: dx={dx}, dy={dy}. "
            "The raster will use dx and dy separately."
        )

    n_cols = len(xs)
    n_rows = len(ys_desc)

    x_to_col = {float(x): i for i, x in enumerate(xs)}
    y_to_row = {float(y): i for i, y in enumerate(ys_desc)}

    arr = np.full((n_rows, n_cols), NODATA_FLOAT, dtype=np.float32)

    for _, row in grid_df.iterrows():
        x = float(row[x_col])
        y = float(row[y_col])
        value = float(row[value_col])

        r = y_to_row[y]
        c = x_to_col[x]
        arr[r, c] = value

    west = float(xs.min()) - dx / 2.0
    north = float(ys_asc.max()) + dy / 2.0

    transform = from_origin(west, north, dx, dy)

    return arr, transform, dx, dy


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
    """
    1 = high-concentration domain
    0 = non-high valid cell
    255 = NoData
    """
    valid = arr != NODATA_FLOAT

    mask = np.full(arr.shape, NODATA_INT, dtype=np.uint8)
    mask[valid] = 0
    mask[valid & (arr >= threshold)] = 1

    return mask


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

    # Shapefile column names are limited to 10 chars.
    # Keep important fields and shorten names where needed.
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
    }

    for old, new in rename_map.items():
        if old in gdf.columns:
            gdf = gdf.rename(columns={old: new})

    gdf["layer"] = layer_type

    gdf.to_file(out_path, driver="ESRI Shapefile", encoding="utf-8")
    return out_path


def export_mask_polygon(mask_tif_path: Path, out_shp_path: Path, label: str):
    """
    Convert high-mask raster value 1 to polygon shapefile.
    """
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


def export_area_boundary():
    if not MEUSE_AREA_PATH.exists():
        print(f"[WARN] Meuse area file not found, skipped: {MEUSE_AREA_PATH}")
        return None

    df = pd.read_csv(MEUSE_AREA_PATH)
    x_col, y_col = find_xy_columns(df)

    coords = [
        (float(x), float(y))
        for x, y in zip(df[x_col], df[y_col])
    ]

    if len(coords) < 3:
        print(f"[WARN] Not enough area boundary points: {MEUSE_AREA_PATH}")
        return None

    if coords[0] != coords[-1]:
        coords.append(coords[0])

    poly = Polygon(coords)

    if not poly.is_valid:
        poly = poly.buffer(0)

    gdf = gpd.GeoDataFrame(
        {"name": ["Meuse area"]},
        geometry=[poly],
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

    if "background_threshold" not in row.columns:
        raise ValueError("case3_meuse_zinc_sparse_samples.csv must contain background_threshold.")

    if "high_gate_H" not in row.columns:
        raise ValueError("case3_meuse_zinc_sparse_samples.csv must contain high_gate_H.")

    return {
        "background_threshold": float(row["background_threshold"].iloc[0]),
        "high_gate_H": float(row["high_gate_H"].iloc[0]),
        "activated_anomaly_count": int(row["activated_anomaly_count"].iloc[0]),
        "train_count": int(row["train_count"].iloc[0]),
        "validation_count": int(row["validation_count"].iloc[0]),
    }


# ============================================================
# 2. Main export workflow
# ============================================================

def main():
    print("=" * 90)
    print("Export Case 3 Meuse zinc representative ArcGIS layers")
    print("=" * 90)

    required_files = [
        GRID_PRED_PATH,
        TRAIN_POINTS_PATH,
        VALIDATION_POINTS_PATH,
        ACTIVATED_POINTS_PATH,
        SPARSE_SAMPLES_PATH,
    ]

    for path in required_files:
        check_file(path)

    meta = load_background_threshold()
    background_threshold = meta["background_threshold"]
    high_gate_H = meta["high_gate_H"]

    print(f"[INFO] Representative repeat_id: {REPRESENTATIVE_REPEAT_ID}")
    print(f"[INFO] Background threshold: {background_threshold:.6f} mg/kg")
    print(f"[INFO] High-value gate H: {high_gate_H:.6f} mg/kg")
    print(f"[INFO] Training points: {meta['train_count']}")
    print(f"[INFO] Validation points: {meta['validation_count']}")
    print(f"[INFO] Activated anomalies: {meta['activated_anomaly_count']}")

    grid_df = pd.read_csv(GRID_PRED_PATH)

    expected_cols = [
        "standard_idw_zinc",
        "aacs_idw_zinc",
        "standard_minus_aacs",
    ]

    for col in expected_cols:
        if col not in grid_df.columns:
            raise ValueError(f"Expected column not found in grid prediction CSV: {col}")

    print(f"[INFO] Grid prediction points: {len(grid_df)}")

    # ------------------------------------------------------------
    # Build rasters
    # ------------------------------------------------------------
    standard_arr, transform, dx, dy = build_raster_array(grid_df, "standard_idw_zinc")
    aacs_arr, _, _, _ = build_raster_array(grid_df, "aacs_idw_zinc")
    diff_arr, _, _, _ = build_raster_array(grid_df, "standard_minus_aacs")

    print(f"[INFO] Raster shape: {standard_arr.shape}")
    print(f"[INFO] Cell size: dx={dx:.3f} m, dy={dy:.3f} m")

    standard_tif = OUT_DIR / "case3_standard_idw_zinc.tif"
    aacs_tif = OUT_DIR / "case3_aacs_idw_zinc.tif"
    diff_tif = OUT_DIR / "case3_difference_standard_minus_aacs.tif"

    write_float_geotiff(standard_tif, standard_arr, transform)
    write_float_geotiff(aacs_tif, aacs_arr, transform)
    write_float_geotiff(diff_tif, diff_arr, transform)

    print(f"[INFO] Wrote raster: {standard_tif}")
    print(f"[INFO] Wrote raster: {aacs_tif}")
    print(f"[INFO] Wrote raster: {diff_tif}")

    # ------------------------------------------------------------
    # High concentration masks
    # ------------------------------------------------------------
    standard_mask = make_high_mask(standard_arr, background_threshold)
    aacs_mask = make_high_mask(aacs_arr, background_threshold)

    standard_mask_tif = OUT_DIR / "case3_high_mask_standard_background.tif"
    aacs_mask_tif = OUT_DIR / "case3_high_mask_aacs_background.tif"

    write_uint8_geotiff(standard_mask_tif, standard_mask, transform)
    write_uint8_geotiff(aacs_mask_tif, aacs_mask, transform)

    print(f"[INFO] Wrote high mask: {standard_mask_tif}")
    print(f"[INFO] Wrote high mask: {aacs_mask_tif}")

    # ------------------------------------------------------------
    # High domain polygons
    # ------------------------------------------------------------
    standard_poly = OUT_DIR / "case3_standard_high_domain.shp"
    aacs_poly = OUT_DIR / "case3_aacs_high_domain.shp"

    export_mask_polygon(standard_mask_tif, standard_poly, "Standard")
    export_mask_polygon(aacs_mask_tif, aacs_poly, "AACS")

    print(f"[INFO] Wrote high-domain polygon: {standard_poly}")
    print(f"[INFO] Wrote high-domain polygon: {aacs_poly}")

    # ------------------------------------------------------------
    # Point shapefiles
    # ------------------------------------------------------------
    train_shp = OUT_DIR / "case3_train_points.shp"
    validation_shp = OUT_DIR / "case3_validation_points.shp"
    activated_shp = OUT_DIR / "case3_activated_anomalies.shp"

    export_point_shp(TRAIN_POINTS_PATH, train_shp, "train")
    export_point_shp(VALIDATION_POINTS_PATH, validation_shp, "validation")
    export_point_shp(ACTIVATED_POINTS_PATH, activated_shp, "activated")

    print(f"[INFO] Wrote point shapefile: {train_shp}")
    print(f"[INFO] Wrote point shapefile: {validation_shp}")
    print(f"[INFO] Wrote point shapefile: {activated_shp}")

    # ------------------------------------------------------------
    # Optional Meuse boundary and river
    # ------------------------------------------------------------
    area_path = export_area_boundary()
    river_path = export_river_line()

    if area_path:
        print(f"[INFO] Wrote Meuse area boundary: {area_path}")
    if river_path:
        print(f"[INFO] Wrote Meuse river: {river_path}")

    # ------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------
    metadata_path = OUT_DIR / "case3_export_metadata.txt"

    valid_standard = standard_arr[standard_arr != NODATA_FLOAT]
    valid_aacs = aacs_arr[aacs_arr != NODATA_FLOAT]
    valid_diff = diff_arr[diff_arr != NODATA_FLOAT]

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("Case 3 Meuse zinc representative ArcGIS export\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Representative repeat_id: {REPRESENTATIVE_REPEAT_ID}\n")
        f.write(f"CRS: {CRS_EPSG} / Amersfoort RD New\n")
        f.write(f"Training points: {meta['train_count']}\n")
        f.write(f"Validation points: {meta['validation_count']}\n")
        f.write(f"Activated anomalies: {meta['activated_anomaly_count']}\n")
        f.write(f"High-value gate H: {high_gate_H:.6f} mg/kg\n")
        f.write(f"Background threshold for high-domain masks: {background_threshold:.6f} mg/kg\n")
        f.write(f"Raster cell size: dx={dx:.3f} m, dy={dy:.3f} m\n")
        f.write(f"Raster shape: {standard_arr.shape}\n\n")

        f.write("Raster value ranges:\n")
        f.write(f"Standard IDW zinc: min={valid_standard.min():.6f}, max={valid_standard.max():.6f}\n")
        f.write(f"AACS-IDW zinc: min={valid_aacs.min():.6f}, max={valid_aacs.max():.6f}\n")
        f.write(f"Standard minus AACS: min={valid_diff.min():.6f}, max={valid_diff.max():.6f}\n\n")

        f.write("Recommended Figure 8 panels:\n")
        f.write("(a) case3_standard_idw_zinc.tif\n")
        f.write("(b) case3_aacs_idw_zinc.tif\n")
        f.write("(c) case3_difference_standard_minus_aacs.tif\n")
        f.write("(d) case3_standard_high_domain.shp + case3_aacs_high_domain.shp overlay\n\n")

        f.write("Suggested symbology:\n")
        f.write("- Standard/AACS zinc rasters: same color ramp and same class breaks.\n")
        f.write("- Difference raster: diverging ramp centered at 0 if negative values exist.\n")
        f.write("- Standard high domain: red solid outline, no fill.\n")
        f.write("- AACS high domain: blue dashed outline, no fill.\n")
        f.write("- Training points: black small circles.\n")
        f.write("- Activated anomalies: red triangles or stars.\n")

    print(f"[INFO] Wrote metadata: {metadata_path}")

    print("\n" + "=" * 90)
    print("DONE")
    print("=" * 90)
    print(f"All ArcGIS-ready layers are saved in:\n{OUT_DIR}")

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