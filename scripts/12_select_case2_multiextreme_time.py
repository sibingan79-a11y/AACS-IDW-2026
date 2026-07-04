# -*- coding: utf-8 -*-
"""
Select candidate time slices for Case 2: additional multi-extreme rainfall case.

Purpose:
- Scan all time slices in the Ragasa rainfall dataset.
- Detect activated anomalous high-value observations using the final AACS-IDW settings.
- Output candidate times ranked by activated anomaly count and rainfall intensity.

Outputs:
- outputs/tables/case2_candidate_times.csv
- outputs/tables/case2_candidate_activated_anomalies.csv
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

OUT_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRANSFORMER_TO_UTM = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32649",
    always_xy=True
)

# Final AACS-IDW parameters
AACS_K = 5
AACS_T = 2.0
AACS_HIGH_QUANTILE = 0.80
AACS_LAMBDA_SCALE = 2.5
AACS_ALPHA_MIN = 0.6
AACS_ETA = 0.5


# ============================================================
# 1. Utilities
# ============================================================

def project_lonlat_to_km(lon, lat):
    x_m, y_m = TRANSFORMER_TO_UTM.transform(lon, lat)
    return (
        np.asarray(x_m, dtype=float) / 1000.0,
        np.asarray(y_m, dtype=float) / 1000.0
    )


def load_processed_data(csv_path):
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"])

    x_km, y_km = project_lonlat_to_km(
        df["lon"].values,
        df["lat"].values
    )

    df["x_km"] = x_km
    df["y_km"] = y_km

    return df


def pairwise_distances(coords):
    coords = np.asarray(coords, dtype=float)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def robust_mad(values, eps=1e-6):
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return max(1.4826 * mad, eps)


def compute_aacs_parameters(df):
    out = df.copy().reset_index(drop=True)

    coords = out[["x_km", "y_km"]].to_numpy(dtype=float)
    vals = out["value"].to_numpy(dtype=float)
    n = len(vals)

    k_eff = min(AACS_K, n - 1)

    if k_eff < 1:
        raise ValueError("At least two stations are required.")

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

    high_gate = float(np.quantile(vals, AACS_HIGH_QUANTILE))

    out["local_median"] = local_medians
    out["local_scale"] = local_scales
    out["local_anomaly_score"] = scores
    out["kth_neighbor_dist_km"] = kth_dists
    out["high_gate_threshold"] = high_gate

    out["is_activated_anomaly"] = (
        (out["value"] >= high_gate)
        & (out["local_anomaly_score"] > AACS_T)
    )

    out["adaptive_R_km"] = AACS_LAMBDA_SCALE * out["kth_neighbor_dist_km"]

    out["adaptive_alpha"] = AACS_ALPHA_MIN + (1.0 - AACS_ALPHA_MIN) * np.exp(
        -AACS_ETA * np.maximum(out["local_anomaly_score"] - AACS_T, 0.0)
    )
    out["adaptive_alpha"] = out["adaptive_alpha"].clip(AACS_ALPHA_MIN, 1.0)

    out.loc[~out["is_activated_anomaly"], "adaptive_R_km"] = np.inf
    out.loc[~out["is_activated_anomaly"], "adaptive_alpha"] = 1.0

    return out


# ============================================================
# 2. Main
# ============================================================

def main():
    print("=" * 78)
    print("Select candidate time slices for Case 2")
    print("=" * 78)

    df = load_processed_data(DATA_PATH)

    print(f"[INFO] Data path: {DATA_PATH}")
    print(f"[INFO] Records: {len(df)}")
    print(f"[INFO] Stations: {df['station_id'].nunique()}")
    print(f"[INFO] Time slices: {df['time'].nunique()}")

    summary_rows = []
    anomaly_rows = []

    for t, g in df.groupby("time"):
        g = g.copy().reset_index(drop=True)

        diag = compute_aacs_parameters(g)

        activated = diag[diag["is_activated_anomaly"]].copy()

        high_gate = float(diag["high_gate_threshold"].iloc[0])

        if len(activated) > 0:
            background_threshold = float(
                diag.loc[~diag["is_activated_anomaly"], "value"].mean()
            )
        else:
            background_threshold = float(diag["value"].mean())

        activated_names = []
        activated_values = []

        for _, row in activated.iterrows():
            station_name = row["station_name"] if "station_name" in row else ""
            activated_names.append(str(station_name))
            activated_values.append(f"{float(row['value']):.2f}")

            anomaly_rows.append({
                "time": t,
                "station_id": row["station_id"],
                "station_name": station_name,
                "lon": row["lon"],
                "lat": row["lat"],
                "value": row["value"],
                "local_anomaly_score": row["local_anomaly_score"],
                "high_gate_H": high_gate,
                "adaptive_R_km": row["adaptive_R_km"],
                "adaptive_alpha": row["adaptive_alpha"],
            })

        summary_rows.append({
            "time": t,
            "station_count": len(g),
            "max_rainfall": float(g["value"].max()),
            "mean_rainfall": float(g["value"].mean()),
            "nonzero_count": int((g["value"] > 0).sum()),
            "high_gate_H": high_gate,
            "background_threshold": background_threshold,
            "activated_anomaly_count": int(len(activated)),
            "activated_station_names": "; ".join(activated_names),
            "activated_values": "; ".join(activated_values),
        })

    summary_df = pd.DataFrame(summary_rows)

    # Ranking: prioritize multi-extreme time slices, then rainfall intensity and rainy station count.
    summary_df = summary_df.sort_values(
        by=[
            "activated_anomaly_count",
            "max_rainfall",
            "nonzero_count",
            "mean_rainfall",
        ],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    anomaly_df = pd.DataFrame(anomaly_rows)

    out_summary = OUT_DIR / "case2_candidate_times.csv"
    out_anomalies = OUT_DIR / "case2_candidate_activated_anomalies.csv"

    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    anomaly_df.to_csv(out_anomalies, index=False, encoding="utf-8-sig")

    print(f"[INFO] Saved candidate summary: {out_summary}")
    print(f"[INFO] Saved activated anomalies: {out_anomalies}")

    print("\n" + "=" * 78)
    print("TOP 15 CANDIDATE TIME SLICES")
    print("=" * 78)

    show_cols = [
        "time",
        "station_count",
        "max_rainfall",
        "mean_rainfall",
        "nonzero_count",
        "high_gate_H",
        "background_threshold",
        "activated_anomaly_count",
        "activated_station_names",
        "activated_values",
    ]

    print(summary_df[show_cols].head(15).to_string(index=False))

    print("\n[OK] Candidate time selection completed.")


if __name__ == "__main__":
    main()