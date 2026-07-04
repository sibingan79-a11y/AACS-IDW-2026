import numpy as np


def create_regular_grid(coords_km, resolution_km=5.0, buffer_km=20.0):
    """
    Create a regular interpolation grid around observation points.

    Parameters
    ----------
    coords_km : ndarray, shape (n, 2)
        Station coordinates in kilometers.
    resolution_km : float
        Grid spacing in kilometers.
    buffer_km : float
        Extra buffer around station extent.

    Returns
    -------
    grid_x : ndarray, shape (ny, nx)
    grid_y : ndarray, shape (ny, nx)
    grid_points : ndarray, shape (ny*nx, 2)
    """
    coords_km = np.asarray(coords_km, dtype=float)

    x_min = coords_km[:, 0].min() - buffer_km
    x_max = coords_km[:, 0].max() + buffer_km
    y_min = coords_km[:, 1].min() - buffer_km
    y_max = coords_km[:, 1].max() + buffer_km

    x = np.arange(x_min, x_max + resolution_km, resolution_km)
    y = np.arange(y_min, y_max + resolution_km, resolution_km)

    grid_x, grid_y = np.meshgrid(x, y)
    grid_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    return grid_x, grid_y, grid_points