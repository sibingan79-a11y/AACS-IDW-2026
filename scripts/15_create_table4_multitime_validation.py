# -*- coding: utf-8 -*-
"""
Create Table 4: multi-time rainfall validation summary.

This script combines:
- Case 1: 2025-09-24 20:00:00
- Case 2: 2025-09-24 18:00:00

Compared methods:
- Standard IDW
- AACS-IDW

Metrics:
- component_area_km2
- far_field_leakage_area_km2
- leakage_ratio
- peak_preservation_ratio
- reduction percentages of AACS-IDW relative to Standard IDW

Inputs:
- outputs/tables/table3_ablation_morphology_metrics.csv
- outputs/tables/case2_morphology_metrics.csv
- outputs/tables/table3_activated_anomalies.csv
- outputs/tables/case2_activated_anomalies.csv
- data/processed/rainfall_ragasa_processed.csv

Outputs:
- outputs/tables/table4_multitime_rainfall_validation.csv
- outputs/tables/table4_multitime_rainfall_validation_rounded.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 0. Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rainfall_ragasa_processed.csv"

TABLE3_METRICS_PATH = PROJECT_ROOT / "outputs" / "tables" / "table3_ablation_morphology_metrics.csv"
CASE2_METRICS_PATH = PROJECT_ROOT / "outputs" / "tables" / "case2_morphology_metrics.csv"

CASE1_ANOMALIES_PATH = PROJECT_ROOT / "outputs" / "tables" / "table3_activated_anomalies.csv"
CASE2_ANOMALIES_PATH = PROJECT_ROOT / "outputs" / "tables" / "case2_activated_anomalies.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASE_INFO = [
    {
        "case": "Case 1",
        "description": "Strong localized extreme rainfall",
        "time": "2025-09-24 20:00:00",
        "metrics_path": TABLE3_METRICS_PATH,
        "anomalies_path": CASE1_ANOMALIES_PATH,
    },
    {
        "case": "Case 2",
        "description": "Additional multi-extreme rainfall time slice",
        "time": "2025-09-24 18:00:00",
        "metrics_path": CASE2_METRICS_PATH,
        "anomalies_path": CASE2_ANOMALIES_PATH,
    },
]


# ============================================================
# 1. Utility functions
# ============================================================

def check_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_rainfall_metadata(data_path, selected_time):
    df = pd.read_csv(data_path)
    df["time"] = pd.to_datetime(df["time"])

    t = pd.to_datetime(selected_time)
    sub = df[df["time"] == t].copy()

    if sub.empty:
        raise ValueError(f"No rainfall records found for time: {selected_time}")

    return {
        "station_count": int(len(sub)),
        "max_rainfall": float(sub["value"].max()),
        "mean_rainfall": float(sub["value"].mean()),
        "nonzero_count": int((sub["value"] > 0).sum()),
    }


def load_anomaly_metadata(anomalies_path):
    check_file(anomalies_path)

    df = pd.read_csv(anomalies_path)

    if df.empty:
        return {
            "activated_anomaly_count": 0,
            "activated_station_names": "",
            "activated_values": "",
        }

    station_names = []
    values = []

    for _, row in df.iterrows():
        if "station_name" in row:
            station_names.append(str(row["station_name"]))
        else:
            station_names.append(str(row["station_id"]))

        values.append(f"{float(row['value']):.2f}")

    return {
        "activated_anomaly_count": int(len(df)),
        "activated_station_names": "; ".join(station_names),
        "activated_values": "; ".join(values),
    }


def load_metrics_for_case(metrics_path):
    check_file(metrics_path)

    df = pd.read_csv(metrics_path)

    keep_methods = ["Standard IDW", "AACS-IDW"]
    df = df[df["method"].isin(keep_methods)].copy()

    if df.empty:
        raise ValueError(f"No Standard IDW / AACS-IDW rows found in: {metrics_path}")

    method_order = {"Standard IDW": 0, "AACS-IDW": 1}
    df["method_order"] = df["method"].map(method_order)
    df = df.sort_values("method_order").drop(columns=["method_order"]).reset_index(drop=True)

    required_cols = [
        "method",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
    ]

    missing = set(required_cols) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required metric columns in {metrics_path}: {missing}")

    return df[required_cols].copy()


def add_reduction_columns(case_df):
    """
    Add reduction percentages for AACS-IDW relative to Standard IDW.

    Standard IDW rows are left blank for reduction columns.
    AACS-IDW row gets positive reduction percentages:
        reduction = (standard - aacs) / standard * 100
    """
    out = case_df.copy()

    out["component_area_reduction_pct"] = np.nan
    out["far_field_leakage_area_reduction_pct"] = np.nan
    out["leakage_ratio_reduction_pct"] = np.nan

    standard = out[out["method"] == "Standard IDW"]
    aacs = out[out["method"] == "AACS-IDW"]

    if standard.empty or aacs.empty:
        return out

    std_area = float(standard["component_area_km2"].iloc[0])
    std_leakage_area = float(standard["far_field_leakage_area_km2"].iloc[0])
    std_leakage_ratio = float(standard["leakage_ratio"].iloc[0])

    aacs_idx = out.index[out["method"] == "AACS-IDW"][0]

    aacs_area = float(out.loc[aacs_idx, "component_area_km2"])
    aacs_leakage_area = float(out.loc[aacs_idx, "far_field_leakage_area_km2"])
    aacs_leakage_ratio = float(out.loc[aacs_idx, "leakage_ratio"])

    if abs(std_area) > 1e-12:
        out.loc[aacs_idx, "component_area_reduction_pct"] = (
            (std_area - aacs_area) / std_area * 100.0
        )

    if abs(std_leakage_area) > 1e-12:
        out.loc[aacs_idx, "far_field_leakage_area_reduction_pct"] = (
            (std_leakage_area - aacs_leakage_area) / std_leakage_area * 100.0
        )

    if abs(std_leakage_ratio) > 1e-12:
        out.loc[aacs_idx, "leakage_ratio_reduction_pct"] = (
            (std_leakage_ratio - aacs_leakage_ratio) / std_leakage_ratio * 100.0
        )

    return out


# ============================================================
# 2. Main workflow
# ============================================================

def main():
    print("=" * 82)
    print("Create Table 4: multi-time rainfall validation")
    print("=" * 82)

    check_file(DATA_PATH)

    all_rows = []

    for case in CASE_INFO:
        selected_time = case["time"]

        print(f"[INFO] Processing {case['case']}: {selected_time}")

        rainfall_meta = load_rainfall_metadata(DATA_PATH, selected_time)
        anomaly_meta = load_anomaly_metadata(case["anomalies_path"])
        metrics_df = load_metrics_for_case(case["metrics_path"])
        metrics_df = add_reduction_columns(metrics_df)

        for _, row in metrics_df.iterrows():
            record = {
                "case": case["case"],
                "description": case["description"],
                "time": selected_time,
                "station_count": rainfall_meta["station_count"],
                "max_rainfall": rainfall_meta["max_rainfall"],
                "mean_rainfall": rainfall_meta["mean_rainfall"],
                "nonzero_count": rainfall_meta["nonzero_count"],
                "activated_anomaly_count": anomaly_meta["activated_anomaly_count"],
                "activated_station_names": anomaly_meta["activated_station_names"],
                "activated_values": anomaly_meta["activated_values"],
                "method": row["method"],
                "component_area_km2": row["component_area_km2"],
                "far_field_leakage_area_km2": row["far_field_leakage_area_km2"],
                "leakage_ratio": row["leakage_ratio"],
                "peak_preservation_ratio": row["peak_preservation_ratio"],
                "component_area_reduction_pct": row["component_area_reduction_pct"],
                "far_field_leakage_area_reduction_pct": row["far_field_leakage_area_reduction_pct"],
                "leakage_ratio_reduction_pct": row["leakage_ratio_reduction_pct"],
            }

            all_rows.append(record)

    table4_df = pd.DataFrame(all_rows)

    out_csv = OUT_DIR / "table4_multitime_rainfall_validation.csv"
    table4_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    rounded_df = table4_df.copy()

    round_3_cols = [
        "max_rainfall",
        "mean_rainfall",
        "component_area_km2",
        "far_field_leakage_area_km2",
    ]

    round_4_cols = [
        "leakage_ratio",
        "peak_preservation_ratio",
    ]

    round_2_cols = [
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
    ]

    for col in round_3_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(3)

    for col in round_4_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(4)

    for col in round_2_cols:
        if col in rounded_df.columns:
            rounded_df[col] = rounded_df[col].round(2)

    out_rounded_csv = OUT_DIR / "table4_multitime_rainfall_validation_rounded.csv"
    rounded_df.to_csv(out_rounded_csv, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved Table 4: {out_csv}")
    print(f"[INFO] Saved rounded Table 4: {out_rounded_csv}")

    show_cols = [
        "case",
        "time",
        "max_rainfall",
        "activated_anomaly_count",
        "method",
        "component_area_km2",
        "far_field_leakage_area_km2",
        "leakage_ratio",
        "peak_preservation_ratio",
        "component_area_reduction_pct",
        "far_field_leakage_area_reduction_pct",
        "leakage_ratio_reduction_pct",
    ]

    print("\n" + "=" * 82)
    print("TABLE 4 MULTI-TIME RAINFALL VALIDATION")
    print("=" * 82)
    print(rounded_df[show_cols].to_string(index=False))

    print("\n[OK] Table 4 completed.")


if __name__ == "__main__":
    main()