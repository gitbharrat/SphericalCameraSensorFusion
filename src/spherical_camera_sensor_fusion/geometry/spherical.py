"""Conversions between Cartesian and spherical camera coordinates."""

import numpy as np

from spherical_camera_sensor_fusion.models import FloatArray


def cartesian_to_spherical(xyz: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return longitude/latitude pairs and Euclidean ranges for XYZ points.

    Camera coordinates follow ``+x`` right, ``+y`` down, and ``+z`` forward.
    """
    points = _as_xyz(xyz)
    ranges = np.linalg.norm(points, axis=1)
    horizontal_ranges = np.hypot(points[:, 0], points[:, 2])
    longitudes = np.arctan2(points[:, 0], points[:, 2])
    latitudes = np.arctan2(-points[:, 1], horizontal_ranges)
    angles = np.column_stack((longitudes, latitudes))
    return angles, ranges


def spherical_to_cartesian(angles: FloatArray) -> FloatArray:
    """Convert longitude/latitude pairs into unit XYZ camera directions."""
    values = np.asarray(angles, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("angles must have shape (N, 2)")
    longitude = values[:, 0]
    latitude = values[:, 1]
    latitude_scale = np.cos(latitude)
    return np.column_stack(
        (
            np.sin(longitude) * latitude_scale,
            -np.sin(latitude),
            np.cos(longitude) * latitude_scale,
        )
    )


def _as_xyz(xyz: FloatArray) -> FloatArray:
    """Return a validated float64 XYZ array."""
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3)")
    return points
