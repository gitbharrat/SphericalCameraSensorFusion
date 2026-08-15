"""Tests for periodic bilinear RGB sampling."""

import numpy as np
import pytest

from spherical_camera_sensor_fusion.fusion.sampler import BilinearSampler


def test_bilinear_sampling_blends_four_neighbors() -> None:
    """A half-pixel sample should average its four neighbors."""
    image = np.array(
        [
            [[0, 0, 0], [100, 0, 0]],
            [[0, 100, 0], [100, 100, 100]],
        ],
        dtype=np.uint8,
    )

    sampled = BilinearSampler().sample(image, np.array([[0.5, 0.5]]))

    np.testing.assert_allclose(sampled, [[50.0, 50.0, 25.0]])


def test_bilinear_sampling_interpolates_across_horizontal_seam() -> None:
    """The right neighbor of the last column should be the first column."""
    image = np.array([[[20, 0, 0], [0, 0, 0], [100, 0, 0]]], dtype=np.uint8)

    sampled = BilinearSampler().sample(image, np.array([[2.5, 0.0]]))

    np.testing.assert_allclose(sampled, [[60.0, 0.0, 0.0]])


def test_bilinear_sampling_rejects_vertical_wrap() -> None:
    """Vertical coordinates outside the image must fail instead of wrapping."""
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="vertical"):
        BilinearSampler().sample(image, np.array([[0.0, 2.0]]))
