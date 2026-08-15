"""LiDAR projection overlays for equirectangular RGB images."""

from pathlib import Path

import numpy as np

from spherical_camera_sensor_fusion.imaging import (
    draw_filled_circle,
    draw_text,
    rgb_to_bgr,
    write_bgr_image,
)
from spherical_camera_sensor_fusion.models import ImageArray, Projection
from spherical_camera_sensor_fusion.visualization.colors import range_colors

DEFAULT_OVERLAY_POINT_LIMIT = 15_000


def draw_lidar_overlay(
    image: ImageArray,
    projection: Projection,
    point_radius: int = 1,
    max_points: int | None = DEFAULT_OVERLAY_POINT_LIMIT,
) -> ImageArray:
    """Draw an evenly sampled set of projected points over an RGB panorama."""
    canvas = _validate_image(image).copy()
    if point_radius <= 0:
        raise ValueError("point_radius must be positive")
    indices = _display_indices(projection.valid, max_points)
    pixels = np.rint(projection.uv[indices]).astype(np.int64)
    colors = range_colors(projection.range_m[indices])
    for pixel, color in zip(pixels, colors):
        center = (int(pixel[0] % canvas.shape[1]), int(pixel[1]))
        rgb = tuple(int(channel) for channel in color)
        draw_filled_circle(canvas, center, point_radius, rgb)
    return canvas


def compose_comparison(
    first: ImageArray,
    second: ImageArray,
    first_label: str,
    second_label: str,
) -> ImageArray:
    """Join two equally sized RGB images and add readable labels."""
    left = _validate_image(first)
    right = _validate_image(second)
    if left.shape != right.shape:
        raise ValueError("comparison images must have matching shapes")
    comparison = np.concatenate((left, right), axis=1)
    _draw_label(comparison, first_label, 24)
    _draw_label(comparison, second_label, left.shape[1] + 24)
    return comparison


def write_rgb_image(path: Path, image: ImageArray) -> None:
    """Write an RGB image through OpenCV's BGR file interface."""
    rgb = _validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not write_bgr_image(path, rgb_to_bgr(rgb)):
        raise OSError(f"could not write image: {path}")


def _validate_image(image: ImageArray) -> ImageArray:
    """Return a validated uint8 RGB image."""
    values = np.asarray(image)
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if values.dtype != np.uint8:
        raise ValueError("image must use uint8 RGB values")
    return values


def _display_indices(valid: np.ndarray, max_points: int | None) -> np.ndarray:
    """Select evenly spaced valid indices without changing fusion results."""
    indices = np.flatnonzero(valid)
    if max_points is None:
        return indices
    if max_points <= 0:
        raise ValueError("max_points must be positive or None")
    step = max(1, (indices.size + max_points - 1) // max_points)
    return indices[::step]


def _draw_label(image: ImageArray, label: str, horizontal: int) -> None:
    """Draw a high-contrast label on an RGB image."""
    origin = (horizontal, 44)
    draw_text(image, label, origin, (0, 0, 0), 5)
    draw_text(image, label, origin, (255, 255, 255), 2)
