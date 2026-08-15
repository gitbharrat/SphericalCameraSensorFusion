"""Tests for rigid point transformations."""

import numpy as np
import pytest

from spherical_camera_sensor_fusion.geometry.transforms import (
    make_transform,
    perturb_transform,
    transform_points,
)


def test_transform_points_applies_rotation_and_translation() -> None:
    """The rigid transform should use column-vector geometry semantics."""
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transform = make_transform(rotation, np.array([10.0, 20.0, 30.0]))

    transformed = transform_points(np.array([[1.0, 2.0, 3.0]]), transform)

    np.testing.assert_allclose(transformed, [[8.0, 21.0, 33.0]])


def test_make_transform_rejects_non_rotation() -> None:
    """Calibration rotations must remain orthonormal."""
    with pytest.raises(ValueError, match="orthonormal"):
        make_transform(np.ones((3, 3)), np.zeros(3))


def test_perturb_transform_changes_yaw_and_x_translation() -> None:
    """The ablation should visibly alter rotation and translation."""
    transform = np.eye(4)

    perturbed = perturb_transform(transform)

    assert perturbed[0, 3] == pytest.approx(0.1)
    assert not np.allclose(perturbed[:3, :3], np.eye(3))
