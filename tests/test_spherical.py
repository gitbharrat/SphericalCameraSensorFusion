"""Tests for Cartesian and spherical coordinate conversions."""

import numpy as np
import pytest

from spherical_camera_sensor_fusion.geometry.spherical import (
    cartesian_to_spherical,
    spherical_to_cartesian,
)


def test_cartesian_axes_use_camera_coordinate_convention() -> None:
    """Longitude and latitude should follow x-right, y-down, z-forward."""
    points = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    angles, ranges = cartesian_to_spherical(points)

    np.testing.assert_allclose(
        angles,
        [
            [0.0, 0.0],
            [np.pi / 2.0, 0.0],
            [0.0, np.pi / 2.0],
            [0.0, -np.pi / 2.0],
        ],
    )
    np.testing.assert_allclose(ranges, 1.0)


def test_spherical_round_trip_preserves_unit_directions() -> None:
    """Converting through angles should preserve normalized XYZ values."""
    points = np.array([[1.0, 2.0, 3.0], [-2.0, -1.0, 4.0], [3.0, 0.5, -1.0]])
    angles, ranges = cartesian_to_spherical(points)

    directions = spherical_to_cartesian(angles)

    np.testing.assert_allclose(directions, points / ranges[:, np.newaxis])


def test_cartesian_to_spherical_rejects_bad_shape() -> None:
    """XYZ inputs need one row and three columns per point."""
    with pytest.raises(ValueError, match="shape"):
        cartesian_to_spherical(np.ones((3, 2)))
