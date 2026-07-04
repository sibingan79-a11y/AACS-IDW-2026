import numpy as np
from scipy.spatial import cKDTree


def robust_mad(values, eps=1e-12):
    """
    Robust scale estimator based on median absolute deviation.

    Parameters
    ----------
    values : array-like
        Input values.
    eps : float
        Small positive number to avoid zero division.

    Returns
    -------
    scale : float
        Robust standard-deviation-like scale.
    """
    values = np.asarray(values, dtype=float)
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return 1.4826 * mad + eps


def detect_local_high_anomalies(
    coords_km,
    values,
    k=5,
    T=2.0,
    high_quantile=0.80,
    eps=1e-12,
):
    """
    Detect locally anomalous high-value observations using a two-stage criterion.

    Stage 1: local anomaly score based on median + MAD.
        S_i = max(0, (z_i - median(N_i)) / MAD_robust(N_i))

    Stage 2: global high-value gate within the current time slice.
        z_i >= H, where H is the high_quantile of all observations.

    A station is flagged as a local high anomaly only if:
        S_i > T and z_i >= H

    This avoids falsely activating constraints for small absolute values
    that only appear large because their local background is near zero.

    Parameters
    ----------
    coords_km : ndarray, shape (n, 2)
        Projected coordinates in kilometers.
    values : ndarray, shape (n,)
        Observation values.
    k : int
        Number of nearest neighbors.
    T : float
        Local anomaly activation threshold.
    high_quantile : float
        Quantile threshold for global high-value gating.
        Default 0.80 means only the top 20% high values can activate constraints.
    eps : float
        Small number for numerical stability.

    Returns
    -------
    is_anomaly : ndarray, shape (n,), bool
    scores : ndarray, shape (n,)
    kth_dist : ndarray, shape (n,)
    local_median : ndarray, shape (n,)
    local_scale : ndarray, shape (n,)
    high_value_threshold : float
        Global high-value threshold H for the current time slice.
    """
    coords_km = np.asarray(coords_km, dtype=float)
    values = np.asarray(values, dtype=float)

    n = len(values)

    if coords_km.shape[0] != n:
        raise ValueError("coords_km and values must have the same length.")

    if n < 3:
        raise ValueError("At least 3 observations are required.")

    if not (0.0 < high_quantile < 1.0):
        raise ValueError("high_quantile must be between 0 and 1.")

    k_eff = min(k, n - 1)

    tree = cKDTree(coords_km)

    # k_eff + 1 because the nearest point is itself
    dists, idxs = tree.query(coords_km, k=k_eff + 1)

    is_anomaly = np.zeros(n, dtype=bool)
    scores = np.zeros(n, dtype=float)
    kth_dist = np.zeros(n, dtype=float)
    local_median = np.zeros(n, dtype=float)
    local_scale = np.zeros(n, dtype=float)

    high_value_threshold = float(np.quantile(values, high_quantile))

    for i in range(n):
        neighbor_idx = idxs[i][1:]
        neighbor_values = values[neighbor_idx]

        med_i = np.median(neighbor_values)
        scale_i = robust_mad(neighbor_values, eps=eps)

        score_i = max(0.0, (values[i] - med_i) / scale_i)

        local_median[i] = med_i
        local_scale[i] = scale_i
        scores[i] = score_i
        kth_dist[i] = dists[i][-1]

        is_anomaly[i] = (score_i > T) and (values[i] >= high_value_threshold)

    return is_anomaly, scores, kth_dist, local_median, local_scale, high_value_threshold


def smooth_compact_kernel(u, core_ratio=0.5):
    """
    Core-preserving smooth compact-support kernel.

    K(u) = 1,                          0 <= u <= core_ratio
    K(u) = 1 - 3s^2 + 2s^3,             core_ratio < u < 1
    K(u) = 0,                          u >= 1

    where s = (u - core_ratio) / (1 - core_ratio).

    This design preserves the near-source anomaly core and imposes
    smooth attenuation only in the outer influence zone.
    """
    u = np.asarray(u, dtype=float)

    if not (0.0 <= core_ratio < 1.0):
        raise ValueError("core_ratio must be in [0, 1).")

    K = np.zeros_like(u, dtype=float)

    # Core-preserving zone
    core_mask = (u >= 0.0) & (u <= core_ratio)
    K[core_mask] = 1.0

    # Smooth decay zone
    decay_mask = (u > core_ratio) & (u < 1.0)
    s = (u[decay_mask] - core_ratio) / (1.0 - core_ratio)
    K[decay_mask] = 1.0 - 3.0 * s ** 2 + 2.0 * s ** 3

    return K


def compute_adaptive_anomaly_parameters(
    scores,
    kth_dist,
    is_anomaly,
    lambda_scale=1.5,
    alpha_min=0.2,
    eta=0.75,
    T=2.0,
):
    """
    Compute adaptive influence radius R_i and attenuation coefficient alpha_i.

    Adaptive influence radius:

        R_i = lambda_scale * d_{i,k}

    Adaptive attenuation coefficient:

        alpha_i = alpha_min + (1 - alpha_min) * exp[-eta * (S_i - T)]

    Parameters
    ----------
    scores : ndarray
        Local anomaly scores.
    kth_dist : ndarray
        Distance to the k-th nearest neighbor.
    is_anomaly : ndarray, bool
        Anomaly flags.
    lambda_scale : float
        Scale factor for adaptive influence radius.
    alpha_min : float
        Lower bound of alpha_i.
    eta : float
        Sensitivity of alpha_i to anomaly intensity.
    T : float
        Anomaly threshold.

    Returns
    -------
    R_i : ndarray
        Adaptive influence radius. Non-anomalous points are set to np.inf.
    alpha_i : ndarray
        Adaptive attenuation coefficient. Non-anomalous points are set to 1.
    """
    scores = np.asarray(scores, dtype=float)
    kth_dist = np.asarray(kth_dist, dtype=float)
    is_anomaly = np.asarray(is_anomaly, dtype=bool)

    if not (0.0 < alpha_min <= 1.0):
        raise ValueError("alpha_min must be in (0, 1].")

    if lambda_scale <= 0:
        raise ValueError("lambda_scale must be positive.")

    if eta < 0:
        raise ValueError("eta must be non-negative.")

    R_i = np.full_like(scores, np.inf, dtype=float)
    alpha_i = np.ones_like(scores, dtype=float)

    R_i[is_anomaly] = lambda_scale * kth_dist[is_anomaly]

    alpha_i[is_anomaly] = alpha_min + (1.0 - alpha_min) * np.exp(
        -eta * (scores[is_anomaly] - T)
    )

    alpha_i = np.clip(alpha_i, alpha_min, 1.0)

    return R_i, alpha_i


def aacs_idw_predict(
    train_coords_km,
    train_values,
    pred_coords_km,
    p=2.0,
    k=5,
    T=2.0,
    high_quantile=0.80,
    lambda_scale=1.5,
    alpha_min=0.2,
    eta=0.75,
    core_ratio=0.5,
    eps=1e-12,
    return_diagnostics=False,
):
    """
    Adaptive Anomaly-Constrained Smooth Compact-Support IDW.

    For non-anomalous observations:

        w_i = d_i^(-p)

    For locally anomalous high-value observations:

        w_i = d_i^(-p) * K(d_i / R_i) * P_i(d_i / R_i)

    where

        K(u) = 1 - 3u^2 + 2u^3, for 0 <= u < 1
        K(u) = 0,               for u >= 1

    and

        P_i(u) = alpha_i + (1 - alpha_i)(1 - min(u, 1))^2

    The term P_i(u) preserves the anomaly core near the source while
    attenuating far-field dominance.

    Parameters
    ----------
    train_coords_km : ndarray, shape (n, 2)
        Training coordinates in kilometers.
    train_values : ndarray, shape (n,)
        Training observation values.
    pred_coords_km : ndarray, shape (m, 2)
        Prediction coordinates in kilometers.
    p : float
        IDW power exponent.
    k : int
        Number of neighbors for local anomaly detection.
    T : float
        Anomaly threshold.
    lambda_scale : float
        Scale factor for adaptive influence radius.
    alpha_min : float
        Lower bound of adaptive attenuation.
    eta : float
        Sensitivity of attenuation to anomaly intensity.
    eps : float
        Small value for numerical stability.
    return_diagnostics : bool
        Whether to return anomaly and parameter diagnostics.

    Returns
    -------
    predictions : ndarray, shape (m,)
        Predicted values.

    diagnostics : dict, optional
        Returned only if return_diagnostics=True.
    """
    train_coords_km = np.asarray(train_coords_km, dtype=float)
    train_values = np.asarray(train_values, dtype=float)
    pred_coords_km = np.asarray(pred_coords_km, dtype=float)

    if train_coords_km.ndim != 2 or train_coords_km.shape[1] != 2:
        raise ValueError("train_coords_km must have shape (n, 2).")

    if pred_coords_km.ndim != 2 or pred_coords_km.shape[1] != 2:
        raise ValueError("pred_coords_km must have shape (m, 2).")

    if train_coords_km.shape[0] != len(train_values):
        raise ValueError("train_coords_km and train_values must have the same length.")

    (
        is_anomaly,
        scores,
        kth_dist,
        local_median,
        local_scale,
        high_value_threshold,
    ) = detect_local_high_anomalies(
        coords_km=train_coords_km,
        values=train_values,
        k=k,
        T=T,
        high_quantile=high_quantile,
        eps=eps,
    )

    R_i, alpha_i = compute_adaptive_anomaly_parameters(
        scores=scores,
        kth_dist=kth_dist,
        is_anomaly=is_anomaly,
        lambda_scale=lambda_scale,
        alpha_min=alpha_min,
        eta=eta,
        T=T,
    )

    predictions = np.zeros(pred_coords_km.shape[0], dtype=float)

    anomaly_idx = np.where(is_anomaly)[0]

    for j, x in enumerate(pred_coords_km):
        d = np.linalg.norm(train_coords_km - x, axis=1)

        # Exact interpolation at observed points
        nearest_idx = np.argmin(d)
        if d[nearest_idx] < eps:
            predictions[j] = train_values[nearest_idx]
            continue

        base_w = 1.0 / (d ** p + eps)
        w = base_w.copy()

        if len(anomaly_idx) > 0:
            da = d[anomaly_idx]
            Ra = R_i[anomaly_idx]
            aa = alpha_i[anomaly_idx]

            u = da / (Ra + eps)

            K = smooth_compact_kernel(u, core_ratio=core_ratio)

            u_clip = np.minimum(u, 1.0)
            P = aa + (1.0 - aa) * (1.0 - u_clip) ** 2

            w_anomaly = base_w[anomaly_idx] * K * P
            w[anomaly_idx] = w_anomaly

        weight_sum = np.sum(w)

        if weight_sum < eps:
            # Extremely rare fallback. This prevents division by zero.
            # It should not normally happen because non-anomalous points remain active.
            w = base_w
            weight_sum = np.sum(w)

        predictions[j] = np.sum(w * train_values) / weight_sum

    if return_diagnostics:
        diagnostics = {
            "is_anomaly": is_anomaly,
            "scores": scores,
            "kth_dist": kth_dist,
            "local_median": local_median,
            "local_scale": local_scale,
            "high_value_threshold": high_value_threshold,
            "R_i": R_i,
            "alpha_i": alpha_i,
            "core_ratio": core_ratio,
        }
        return predictions, diagnostics

    return predictions


def standard_idw_predict(
    train_coords_km,
    train_values,
    pred_coords_km,
    p=2.0,
    eps=1e-12,
):
    """
    Standard IDW prediction. This is kept as a baseline.
    """
    train_coords_km = np.asarray(train_coords_km, dtype=float)
    train_values = np.asarray(train_values, dtype=float)
    pred_coords_km = np.asarray(pred_coords_km, dtype=float)

    predictions = np.zeros(pred_coords_km.shape[0], dtype=float)

    for j, x in enumerate(pred_coords_km):
        d = np.linalg.norm(train_coords_km - x, axis=1)

        nearest_idx = np.argmin(d)
        if d[nearest_idx] < eps:
            predictions[j] = train_values[nearest_idx]
            continue

        w = 1.0 / (d ** p + eps)
        predictions[j] = np.sum(w * train_values) / np.sum(w)

    return predictions