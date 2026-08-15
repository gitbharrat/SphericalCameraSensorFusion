"""Attach sampled image colors to LiDAR geometry."""

import numpy as np

from spherical_camera_sensor_fusion.models import (
    ColorizedCloud,
    FloatArray,
    ImageArray,
)


def colorize(
    points_lidar: FloatArray,
    rgb: FloatArray,
    valid: np.ndarray,
) -> ColorizedCloud:
    """Return valid LiDAR points with rounded uint8 RGB colors."""
    points = _validate_points(points_lidar)
    colors = _validate_colors(rgb, points.shape[0])
    mask = _validate_mask(valid, points.shape[0])
    selected_colors = np.clip(np.rint(colors[mask]), 0, 255).astype(np.uint8)
    return ColorizedCloud(xyz=points[mask], rgb=selected_colors)


def _validate_points(points_lidar: FloatArray) -> FloatArray:
    """Return a validated XYZ array."""
    points = np.asarray(points_lidar, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_lidar must have shape (N, 3)")
    return points


def _validate_colors(rgb: FloatArray, count: int) -> FloatArray:
    """Return a validated RGB array aligned with the points."""
    colors = np.asarray(rgb, dtype=np.float64)
    if colors.shape != (count, 3):
        raise ValueError("rgb must have shape (N, 3)")
    return colors


def _validate_mask(valid: np.ndarray, count: int) -> np.ndarray:
    """Return a boolean validity mask aligned with the points."""
    mask = np.asarray(valid, dtype=np.bool_)
    if mask.shape != (count,):
        raise ValueError("valid must have shape (N,)")
    return mask


def empty_color_array(count: int) -> ImageArray:
    """Create one black uint8 RGB row for every input point."""
    if count < 0:
        raise ValueError("count cannot be negative")
    return np.zeros((count, 3), dtype=np.uint8)
