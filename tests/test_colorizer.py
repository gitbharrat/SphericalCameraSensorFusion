"""Tests for attaching image colors to LiDAR points."""

import numpy as np

from spherical_camera_sensor_fusion.fusion.colorizer import colorize


def test_colorize_keeps_original_geometry_for_valid_points() -> None:
    """Only validity should filter geometry; projection must not alter XYZ."""
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    colors = np.array([[10.4, 20.5, 30.6], [300.0, -1.0, 40.0]])

    cloud = colorize(points, colors, np.array([True, False]))

    np.testing.assert_array_equal(cloud.xyz, points[:1])
    np.testing.assert_array_equal(cloud.rgb, [[10, 20, 31]])
