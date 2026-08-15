"""Tests for readable LiDAR projection overlays."""

import numpy as np
import pytest

from spherical_camera_sensor_fusion.models import Projection
from spherical_camera_sensor_fusion.visualization.overlay import draw_lidar_overlay


def test_overlay_limits_display_points_without_changing_image_shape() -> None:
    """Display sampling should prevent dense scans from covering the panorama."""
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    projection = Projection(
        uv=np.array([[1.0, 1.0], [8.0, 8.0]]),
        valid=np.array([True, True]),
        range_m=np.array([1.0, 2.0]),
    )

    overlay = draw_lidar_overlay(image, projection, max_points=1)

    assert overlay.shape == image.shape
    assert np.any(overlay[1, 1] != 0)
    assert np.all(overlay[8, 8] == 0)
    assert np.all(image == 0)


def test_overlay_can_draw_every_valid_point() -> None:
    """Passing no point limit should retain the full diagnostic projection."""
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    projection = Projection(
        uv=np.array([[1.0, 1.0], [8.0, 8.0]]),
        valid=np.array([True, True]),
        range_m=np.array([1.0, 2.0]),
    )

    overlay = draw_lidar_overlay(image, projection, max_points=None)

    assert np.any(overlay[1, 1] != 0)
    assert np.any(overlay[8, 8] != 0)


def test_overlay_rejects_non_positive_point_limit() -> None:
    """A numeric point limit must retain at least one point."""
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    projection = Projection(
        uv=np.array([[0.0, 0.0]]),
        valid=np.array([True]),
        range_m=np.array([1.0]),
    )

    with pytest.raises(ValueError, match="max_points"):
        draw_lidar_overlay(image, projection, max_points=0)
