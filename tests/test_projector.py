"""Integration tests for the complete in-memory fusion pipeline."""

import numpy as np

from spherical_camera_sensor_fusion.camera.equirectangular import (
    EquirectangularCamera,
)
from spherical_camera_sensor_fusion.fusion.projector import fuse_frame
from spherical_camera_sensor_fusion.models import Calibration, Frame


def test_fuse_frame_samples_rgb_and_retains_lidar_geometry() -> None:
    """A forward point should inherit the panorama's center pixel color."""
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[2, 4] = [10, 20, 30]
    points = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    frame = Frame(
        image=image,
        points_lidar=points,
        calibration=Calibration(camera_from_lidar=np.eye(4)),
        frame_id="frame_000",
    )

    result = fuse_frame(frame, EquirectangularCamera(width=8, height=4))

    np.testing.assert_array_equal(result.cloud.xyz, points[:1])
    np.testing.assert_array_equal(result.cloud.rgb, [[10, 20, 30]])
