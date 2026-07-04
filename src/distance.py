import numpy as np
from pyproj import Transformer


def lonlat_to_projected_km(lon, lat, epsg_code="EPSG:32649"):
    """
    Convert longitude and latitude to projected coordinates in kilometers.

    Default EPSG:32649 = WGS 84 / UTM zone 49N.
    This is suitable for Guangdong and nearby South China coastal regions.

    Parameters
    ----------
    lon : array-like
        Longitude values.
    lat : array-like
        Latitude values.
    epsg_code : str
        Target projected coordinate system.

    Returns
    -------
    coords_km : ndarray, shape (n, 2)
        Projected x, y coordinates in kilometers.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        epsg_code,
        always_xy=True
    )

    x_m, y_m = transformer.transform(lon, lat)

    coords_km = np.column_stack([x_m, y_m]) / 1000.0

    return coords_km


def pairwise_distance_matrix(coords_a, coords_b=None):
    """
    Compute Euclidean distance matrix between two coordinate arrays.

    Parameters
    ----------
    coords_a : ndarray, shape (n, 2)
    coords_b : ndarray, shape (m, 2), optional

    Returns
    -------
    distances : ndarray, shape (n, m)
    """
    coords_a = np.asarray(coords_a, dtype=float)

    if coords_b is None:
        coords_b = coords_a
    else:
        coords_b = np.asarray(coords_b, dtype=float)

    diff = coords_a[:, None, :] - coords_b[None, :, :]
    distances = np.sqrt(np.sum(diff ** 2, axis=2))

    return distances