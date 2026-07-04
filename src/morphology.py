import numpy as np
from scipy.ndimage import label


def connected_component_around_point(mask, grid_x, grid_y, point_xy):
    """
    Find the connected high-value component that contains the grid cell
    nearest to a given point.

    Parameters
    ----------
    mask : ndarray, shape (ny, nx), bool
        High-value mask.
    grid_x, grid_y : ndarray
        Grid coordinate arrays.
    point_xy : array-like, shape (2,)
        Target point coordinate.

    Returns
    -------
    component_mask : ndarray, bool
        Connected component around the target point.
    """
    point_xy = np.asarray(point_xy, dtype=float)

    dist2 = (grid_x - point_xy[0]) ** 2 + (grid_y - point_xy[1]) ** 2
    nearest_flat = np.argmin(dist2)
    nearest_idx = np.unravel_index(nearest_flat, grid_x.shape)

    labeled, num_features = label(mask)

    target_label = labeled[nearest_idx]

    if target_label == 0:
        # If the nearest grid cell is not above threshold,
        # use the nearest above-threshold cell instead.
        high_idx = np.argwhere(mask)
        if len(high_idx) == 0:
            return np.zeros_like(mask, dtype=bool)

        high_coords = np.column_stack([
            grid_x[mask],
            grid_y[mask],
        ])

        d2_high = np.sum((high_coords - point_xy) ** 2, axis=1)
        nearest_high = high_idx[np.argmin(d2_high)]
        target_label = labeled[tuple(nearest_high)]

        if target_label == 0:
            return np.zeros_like(mask, dtype=bool)

    component_mask = labeled == target_label

    return component_mask


def compute_bullseye_metrics_for_anomaly(
    prediction_grid,
    grid_x,
    grid_y,
    anomaly_xy,
    anomaly_value,
    reference_radius_km,
    background_threshold,
    grid_resolution_km=5.0,
    peak_search_radius_km=10.0,
):
    """
    Compute morphology metrics around one anomalous observation.

    Metrics
    -------
    dominant_radius_km:
        Maximum distance of the connected high-value component from the anomaly.

    component_area_km2:
        Area of the connected high-value component.

    far_field_leakage_area_km2:
        Area of the same component located outside the reference influence radius.

    leakage_ratio:
        far_field_leakage_area / component_area.

    local_peak_value:
        Maximum interpolated value within peak_search_radius_km.

    peak_preservation_ratio:
        local_peak_value / anomaly_value.
    """
    anomaly_xy = np.asarray(anomaly_xy, dtype=float)

    high_mask = prediction_grid >= background_threshold

    component_mask = connected_component_around_point(
        mask=high_mask,
        grid_x=grid_x,
        grid_y=grid_y,
        point_xy=anomaly_xy,
    )

    cell_area = grid_resolution_km ** 2

    if not np.any(component_mask):
        return {
            "dominant_radius_km": 0.0,
            "component_area_km2": 0.0,
            "far_field_leakage_area_km2": 0.0,
            "leakage_ratio": 0.0,
            "local_peak_value": np.nan,
            "peak_preservation_ratio": np.nan,
        }

    dist = np.sqrt((grid_x - anomaly_xy[0]) ** 2 + (grid_y - anomaly_xy[1]) ** 2)

    dominant_radius = float(np.max(dist[component_mask]))

    component_area = float(np.sum(component_mask) * cell_area)

    far_field_mask = component_mask & (dist > reference_radius_km)
    far_field_area = float(np.sum(far_field_mask) * cell_area)

    leakage_ratio = far_field_area / component_area if component_area > 0 else 0.0

    peak_mask = dist <= peak_search_radius_km
    if np.any(peak_mask):
        local_peak_value = float(np.max(prediction_grid[peak_mask]))
        peak_preservation_ratio = local_peak_value / anomaly_value if anomaly_value > 0 else np.nan
    else:
        local_peak_value = np.nan
        peak_preservation_ratio = np.nan

    return {
        "dominant_radius_km": dominant_radius,
        "component_area_km2": component_area,
        "far_field_leakage_area_km2": far_field_area,
        "leakage_ratio": leakage_ratio,
        "local_peak_value": local_peak_value,
        "peak_preservation_ratio": peak_preservation_ratio,
    }