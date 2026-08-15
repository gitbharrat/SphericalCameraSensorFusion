"""Tests for true equirectangular camera projection."""

import numpy as np
import pytest

from spherical_camera_sensor_fusion.camera.equirectangular import (
    EquirectangularCamera,
)


def test_project_maps_cardinal_directions() -> None:
    """Known camera directions should land on known panorama locations."""
    camera = EquirectangularCamera(width=800, height=400)
    points = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
        ]
    )

    projection = camera.project(points)

    np.testing.assert_allclose(
        projection.uv,
        [[400.0, 200.0], [600.0, 200.0], [200.0, 200.0], [0.0, 200.0], [400.0, 0.0]],
        atol=1e-12,
    )
    assert np.all(projection.valid)


def test_horizontal_seam_wraps_but_vertical_edge_does_not() -> None:
    """The panorama is periodic only along its horizontal coordinate."""
    camera = EquirectangularCamera(width=800, height=400)
    points = np.array(
        [
            [0.0, 0.0, -1.0],
            [1e-9, 0.0, -1.0],
            [-1e-9, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
    )

    projection = camera.project(points)

    assert projection.uv[0, 0] == pytest.approx(0.0)
    assert 0.0 <= projection.uv[1, 0] < camera.width
    assert 0.0 <= projection.uv[2, 0] < camera.width
    assert not projection.valid[3]
    assert projection.uv[3, 1] == pytest.approx(camera.height)


def test_vertical_crop_keeps_full_panorama_angular_scale() -> None:
    """HELVIPAD's crop must not compress latitude into its stored height."""
    camera = EquirectangularCamera(
        width=1920,
        height=512,
        full_height=960,
        crop_top=192,
    )

    projection = camera.project(np.array([[0.0, 0.0, 1.0]]))

    np.testing.assert_allclose(projection.uv, [[960.0, 288.0]])
    assert projection.valid[0]


def test_project_unproject_round_trip() -> None:
    """Valid pixel rays should return to their original image coordinates."""
    camera = EquirectangularCamera(width=800, height=400)
    pixels = np.array([[0.0, 200.0], [250.5, 100.25], [799.0, 399.0]])

    projection = camera.project(camera.unproject(pixels))

    np.testing.assert_allclose(projection.uv, pixels, atol=1e-10)


def test_cropped_project_unproject_round_trip() -> None:
    """Cropped panorama pixels should preserve their full-sphere rays."""
    camera = EquirectangularCamera(
        width=1920,
        height=512,
        full_height=960,
        crop_top=192,
    )
    pixels = np.array([[0.0, 288.0], [800.5, 100.25], [1919.0, 500.0]])

    projection = camera.project(camera.unproject(pixels))

    np.testing.assert_allclose(projection.uv, pixels, atol=1e-10)


def test_zero_range_is_invalid() -> None:
    """The camera cannot project a point at its own origin."""
    camera = EquirectangularCamera(width=800, height=400)

    projection = camera.project(np.zeros((1, 3)))

    assert not projection.valid[0]
