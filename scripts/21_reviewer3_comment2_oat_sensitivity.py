# -*- coding: utf-8 -*-
"""
Reviewer 3 - Comment 2
One-at-a-time (OAT) sensitivity analysis for k, T, q, alpha_min, and c.

Purpose
-------
This script performs a minimal, targeted sensitivity analysis around the
final AACS-IDW configuration without a five-dimensional factorial search.

Final/reference configuration
-----------------------------
p = 2.0
k = 5
T = 2.0
q = 0.80
lambda = 2.5
alpha_min = 0.6
eta = 0.5
c = 0.5

OAT levels
----------
k         : 3, 5, 7, 9
T         : 1.5, 2.0, 2.5, 3.0
q         : 0.70, 0.80, 0.90
alpha_min : 0.4, 0.6, 0.8
c         : 0.3, 0.5, 0.7

Outputs
-------
outputs/tables/reviewer3_comment2_oat_unique_configs.csv
outputs/tables/reviewer3_comment2_oat_sensitivity.csv

Metrics
-------
1. Time-mean LOOCV RMSE, MAE, Bias over all rainfall time slices
2. Activated-anomaly count over all full time slices:
   mean, min, max
3. Representative-case morphology at 2025-09-24 20:00:
   activated count, component area, far-field leakage area,
   leakage ratio, peak-preservation ratio

Notes
-----
- Only one parameter is varied at a time; all others remain at the final values.
- The representative morphology calculation reuses the exact definitions
  implemented in scripts/09b_ablation_morphology_metrics.py.
- No plotting is performed.
"""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd


# ============================================================
# 0. Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNIQUE_OUT = OUT_DIR / "reviewer3_comment2_oat_unique_configs.csv"
LONG_OUT = OUT_DIR / "reviewer3_comment2_oat_sensitivity.csv"

MORPH_SCRIPT = PROJECT_ROOT / "scripts" / "09b_ablation_morphology_metrics.py"


# ============================================================
# 1. Imports from current project implementation
# ============================================================

from src.data_io import (
    load_processed_rainfall,
    dataframe_to_arrays,
)
from src.validation import loocv_one_time_slice
from src.aacs_idw import detect_local_high_anomalies


# Load morphology script dynamically so that we reuse its exact
# representative-case grid and morphology definitions.
if not MORPH_SCRIPT.exists():
    raise FileNotFoundError(
        f"Required morphology script not found:\n{MORPH_SCRIPT}"
    )

spec = importlib.util.spec_from_file_location(
    "table3_morphology_module",
    MORPH_SCRIPT
)
morph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(morph)


# ============================================================
# 2. Final/reference parameters and OAT grids
# ============================================================

FINAL = {
    "p": 2.0,
    "k": 5,
    "T": 2.0,
    "q": 0.80,
    "lambda_scale": 2.5,
    "alpha_min": 0.6,
    "eta": 0.5,
    "c": 0.5,
}

OAT_LEVELS = {
    "k": [3, 5, 7, 9],
    "T": [1.5, 2.0, 2.5, 3.0],
    "q": [0.70, 0.80, 0.90],
    "alpha_min": [0.4, 0.6, 0.8],
    "c": [0.3, 0.5, 0.7],
}

REPRESENTATIVE_TIME = "2025-09-24 20:00:00"


# ============================================================
# 3. Configuration helpers
# ============================================================

def make_config(parameter=None, value=None):
    cfg = FINAL.copy()
    if parameter is not None:
        cfg[parameter] = value
    return cfg


def config_key(cfg):
    """Hashable key for avoiding duplicate computation."""
    return (
        float(cfg["p"]),
        int(cfg["k"]),
        float(cfg["T"]),
        float(cfg["q"]),
        float(cfg["lambda_scale"]),
        float(cfg["alpha_min"]),
        float(cfg["eta"]),
        float(cfg["c"]),
    )


def config_label(cfg):
    return (
        f"k={cfg['k']},T={cfg['T']},q={cfg['q']},"
        f"lambda={cfg['lambda_scale']},alpha_min={cfg['alpha_min']},"
        f"eta={cfg['eta']},c={cfg['c']}"
    )


# ============================================================
# 4. LOOCV accuracy
# ============================================================

def compute_time_mean_loocv(df, cfg):
    rows = []

    for t, g in df.groupby("time"):
        g = g.sort_values("station_id").reset_index(drop=True)

        if len(g) < 10:
            continue

        metrics, _ = loocv_one_time_slice(
            slice_df=g,
            method="aacs",
            p=cfg["p"],
            k=cfg["k"],
            T=cfg["T"],
            high_quantile=cfg["q"],
            lambda_scale=cfg["lambda_scale"],
            alpha_min=cfg["alpha_min"],
            eta=cfg["eta"],
            core_ratio=cfg["c"],
        )

        rows.append({
            "time": t,
            "RMSE": float(metrics["RMSE"]),
            "MAE": float(metrics["MAE"]),
            "Bias": float(metrics["Bias"]),
            "n_stations": len(g),
        })

    per_time = pd.DataFrame(rows)

    if per_time.empty:
        raise RuntimeError("No valid time slices were available for LOOCV.")

    return {
        "time_mean_RMSE": float(per_time["RMSE"].mean()),
        "time_mean_MAE": float(per_time["MAE"].mean()),
        "time_mean_Bias": float(per_time["Bias"].mean()),
        "n_time_slices": int(len(per_time)),
    }


# ============================================================
# 5. Activated-anomaly counts on full time slices
# ============================================================

def compute_activation_counts(df, cfg):
    counts = []

    for t, g in df.groupby("time"):
        g = g.sort_values("station_id").reset_index(drop=True)

        coords, values = dataframe_to_arrays(g)

        is_anomaly, *_ = detect_local_high_anomalies(
            coords_km=coords,
            values=values,
            k=cfg["k"],
            T=cfg["T"],
            high_quantile=cfg["q"],
        )

        counts.append(int(np.sum(is_anomaly)))

    counts = np.asarray(counts, dtype=int)

    return {
        "activated_count_mean": float(np.mean(counts)),
        "activated_count_min": int(np.min(counts)),
        "activated_count_max": int(np.max(counts)),
    }


# ============================================================
# 6. Representative morphology using exact Table 3 definitions
# ============================================================

def set_morph_globals(cfg):
    """
    Update globals in 09b_ablation_morphology_metrics.py so its exact
    morphology code is evaluated under the current OAT configuration.
    """
    morph.P_IDW = float(cfg["p"])
    morph.AACS_K = int(cfg["k"])
    morph.AACS_T = float(cfg["T"])
    morph.AACS_HIGH_QUANTILE = float(cfg["q"])
    morph.AACS_LAMBDA_SCALE = float(cfg["lambda_scale"])
    morph.AACS_ALPHA_MIN = float(cfg["alpha_min"])
    morph.AACS_ETA = float(cfg["eta"])
    morph.AACS_CORE_RATIO = float(cfg["c"])


def compute_representative_morphology(cfg):
    set_morph_globals(cfg)

    rep_df = morph.load_time_slice(
        morph.DATA_PATH,
        REPRESENTATIVE_TIME
    )

    diag = morph.compute_aacs_parameters(rep_df)

    activated_df = (
        diag[diag["is_activated_anomaly"]]
        .copy()
        .reset_index(drop=True)
    )

    activated_count = int(len(activated_df))

    if activated_df.empty:
        return {
            "representative_activated_count": 0,
            "component_area_km2": np.nan,
            "far_field_leakage_area_km2": np.nan,
            "leakage_ratio": np.nan,
            "peak_preservation_ratio": np.nan,
            "background_threshold": np.nan,
        }

    background_threshold = float(
        diag.loc[~diag["is_activated_anomaly"], "value"].mean()
    )

    grid_x, grid_y = morph.create_regular_grid(rep_df)

    pred_grid = morph.predict_grid(
        method="aacs",
        grid_x=grid_x,
        grid_y=grid_y,
        diag_df=diag
    )

    metrics = morph.compute_morphology_metrics(
        method_name="AACS-IDW",
        pred_grid=pred_grid,
        grid_x=grid_x,
        grid_y=grid_y,
        activated_df=activated_df,
        background_threshold=background_threshold,
    )

    return {
        "representative_activated_count": activated_count,
        "component_area_km2": float(metrics["component_area_km2"]),
        "far_field_leakage_area_km2": float(
            metrics["far_field_leakage_area_km2"]
        ),
        "leakage_ratio": float(metrics["leakage_ratio"]),
        "peak_preservation_ratio": float(
            metrics["peak_preservation_ratio"]
        ),
        "background_threshold": background_threshold,
    }


# ============================================================
# 7. Evaluate one unique configuration
# ============================================================

def evaluate_config(df, cfg):
    result = {
        "config_label": config_label(cfg),
        "p": cfg["p"],
        "k": cfg["k"],
        "T": cfg["T"],
        "q": cfg["q"],
        "lambda_scale": cfg["lambda_scale"],
        "alpha_min": cfg["alpha_min"],
        "eta": cfg["eta"],
        "c": cfg["c"],
    }

    result.update(compute_time_mean_loocv(df, cfg))
    result.update(compute_activation_counts(df, cfg))
    result.update(compute_representative_morphology(cfg))

    return result


# ============================================================
# 8. Main
# ============================================================

def main():
    print("=" * 90)
    print("Reviewer 3 - Comment 2: OAT sensitivity for k, T, q, alpha_min, c")
    print("=" * 90)

    df = load_processed_rainfall()

    print(f"[INFO] Records     : {len(df)}")
    print(f"[INFO] Stations    : {df['station_id'].nunique()}")
    print(f"[INFO] Time slices : {df['time'].nunique()}")
    print(f"[INFO] Representative time: {REPRESENTATIVE_TIME}")

    # --------------------------------------------------------
    # Build all requested OAT rows
    # --------------------------------------------------------
    requested_rows = []

    for parameter, levels in OAT_LEVELS.items():
        for level in levels:
            cfg = make_config(parameter, level)
            requested_rows.append({
                "varied_parameter": parameter,
                "tested_value": level,
                "is_reference_level": bool(
                    np.isclose(float(level), float(FINAL[parameter]))
                ),
                "config": cfg,
            })

    # --------------------------------------------------------
    # Compute each unique configuration once
    # --------------------------------------------------------
    unique_configs = {}
    for row in requested_rows:
        key = config_key(row["config"])
        unique_configs[key] = row["config"]

    print(
        f"[INFO] OAT table rows       : {len(requested_rows)} "
        f"(reference repeated by parameter)"
    )
    print(f"[INFO] Unique computations  : {len(unique_configs)}")

    computed = {}

    for idx, (key, cfg) in enumerate(unique_configs.items(), start=1):
        print("\n" + "-" * 90)
        print(
            f"[{idx}/{len(unique_configs)}] "
            f"{config_label(cfg)}"
        )

        result = evaluate_config(df, cfg)
        computed[key] = result

        print(
            "[RESULT] "
            f"RMSE={result['time_mean_RMSE']:.6f}, "
            f"MAE={result['time_mean_MAE']:.6f}, "
            f"Bias={result['time_mean_Bias']:.6f}, "
            f"Activated mean={result['activated_count_mean']:.2f}, "
            f"Rep activated={result['representative_activated_count']}, "
            f"Component={result['component_area_km2']:.1f}, "
            f"Leakage={result['far_field_leakage_area_km2']:.1f}, "
            f"Ratio={result['leakage_ratio']:.4f}, "
            f"Peak={result['peak_preservation_ratio']:.4f}"
        )

    # --------------------------------------------------------
    # Save unique computed configurations
    # --------------------------------------------------------
    unique_df = pd.DataFrame(list(computed.values()))
    unique_df.to_csv(
        UNIQUE_OUT,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Create reviewer-facing long OAT table
    # --------------------------------------------------------
    long_rows = []

    for request in requested_rows:
        key = config_key(request["config"])
        result = computed[key].copy()

        row = {
            "varied_parameter": request["varied_parameter"],
            "tested_value": request["tested_value"],
            "is_reference_level": request["is_reference_level"],
            **result,
        }
        long_rows.append(row)

    long_df = pd.DataFrame(long_rows)

    # Order parameters explicitly
    param_order = {
        "k": 1,
        "T": 2,
        "q": 3,
        "alpha_min": 4,
        "c": 5,
    }

    long_df["_order"] = long_df["varied_parameter"].map(param_order)
    long_df = (
        long_df
        .sort_values(["_order", "tested_value"])
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    long_df.to_csv(
        LONG_OUT,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 90)
    print("[OK] OAT sensitivity analysis completed.")
    print(f"[OK] Unique configurations: {UNIQUE_OUT}")
    print(f"[OK] Reviewer-facing table: {LONG_OUT}")
    print("=" * 90)

    # Compact console table
    show_cols = [
        "varied_parameter",
        "tested_value",
        "is_reference_level",
        "time_mean_RMSE",
        "time_mean_MAE",
        "time_mean_Bias",
        "activated_count_mean",
        "representative_activated_count",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
    ]

    print("\nReviewer-facing OAT summary:\n")
    print(long_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
