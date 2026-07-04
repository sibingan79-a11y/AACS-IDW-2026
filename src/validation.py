import numpy as np

from .data_io import dataframe_to_arrays
from .aacs_idw import aacs_idw_predict, standard_idw_predict
from .metrics import error_summary


def loocv_one_time_slice(
    slice_df,
    method="aacs",
    p=2.0,
    k=5,
    T=2.0,
    high_quantile=0.80,
    lambda_scale=1.0,
    alpha_min=0.2,
    eta=0.75,
    core_ratio=0.5,
):
    """
    Run leave-one-out cross-validation for one time slice.

    Important:
    In each LOOCV fold, anomaly detection is performed using only
    the training stations. The held-out station is not involved.
    """
    coords_km, values = dataframe_to_arrays(slice_df)

    preds = np.zeros(len(values), dtype=float)

    for i in range(len(values)):
        train_mask = np.ones(len(values), dtype=bool)
        train_mask[i] = False

        train_coords = coords_km[train_mask]
        train_values = values[train_mask]
        test_coord = coords_km[i:i + 1]

        if method == "standard":
            pred = standard_idw_predict(
                train_coords_km=train_coords,
                train_values=train_values,
                pred_coords_km=test_coord,
                p=p,
            )[0]

        elif method == "aacs":
            pred = aacs_idw_predict(
                train_coords_km=train_coords,
                train_values=train_values,
                pred_coords_km=test_coord,
                p=p,
                k=k,
                T=T,
                high_quantile=high_quantile,
                lambda_scale=lambda_scale,
                alpha_min=alpha_min,
                eta=eta,
                core_ratio=core_ratio,
            )[0]

        else:
            raise ValueError(f"Unknown method: {method}")

        preds[i] = pred

    metrics = error_summary(values, preds)

    pred_df = slice_df.copy()
    pred_df["observed"] = values
    pred_df[f"pred_{method}"] = preds
    pred_df[f"error_{method}"] = preds - values
    pred_df["method"] = method

    return metrics, pred_df