"""Orchestration for projecting and colorizing a frame."""

from spherical_camera_sensor_fusion.camera.equirectangular import (
    EquirectangularCamera,
)
from spherical_camera_sensor_fusion.fusion.colorizer import colorize
from spherical_camera_sensor_fusion.fusion.sampler import BilinearSampler
from spherical_camera_sensor_fusion.geometry.transforms import transform_points
from spherical_camera_sensor_fusion.models import Frame, FusionResult


def fuse_frame(
    frame: Frame,
    camera: EquirectangularCamera,
    sampler: BilinearSampler | None = None,
) -> FusionResult:
    """Run transformation, projection, sampling, and color attachment."""
    image_sampler = sampler or BilinearSampler()
    points_camera = transform_points(
        frame.points_lidar,
        frame.calibration.camera_from_lidar,
    )
    projection = camera.project(points_camera)
    colors = image_sampler.sample_projection(frame.image, projection)
    cloud = colorize(frame.points_lidar, colors, projection.valid)
    return FusionResult(
        points_camera=points_camera,
        projection=projection,
        colors=colors,
        cloud=cloud,
    )
