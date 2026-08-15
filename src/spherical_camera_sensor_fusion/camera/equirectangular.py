"""True spherical projection for equirectangular images."""

from dataclasses import dataclass

import numpy as np

from spherical_camera_sensor_fusion.geometry.spherical import (
    cartesian_to_spherical,
    spherical_to_cartesian,
)
from spherical_camera_sensor_fusion.models import FloatArray, Projection


@dataclass(frozen=True)
class EquirectangularCamera:
    """Project a full or vertically cropped equirectangular panorama."""

    width: int
    height: int
    full_height: int | None = None
    crop_top: int = 0
    minimum_range_m: float = 1e-8

    def __post_init__(self) -> None:
        """Validate image dimensions, crop, and minimum range."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if self.projection_height < self.height:
            raise ValueError("full_height cannot be smaller than image height")
        if self.crop_top < 0 or self.crop_top + self.height > self.projection_height:
            raise ValueError("vertical crop lies outside the full panorama")
        if self.minimum_range_m <= 0.0:
            raise ValueError("minimum_range_m must be positive")

    @property
    def projection_height(self) -> int:
        """Return the uncropped height used for angular projection."""
        return self.full_height or self.height

    def project(self, xyz_camera: FloatArray) -> Projection:
        """Project camera-frame XYZ points into floating-point image pixels."""
        angles, ranges = cartesian_to_spherical(xyz_camera)
        longitude = angles[:, 0]
        latitude = angles[:, 1]
        horizontal = self.width * (longitude / (2.0 * np.pi) + 0.5)
        vertical_full = self.projection_height * (0.5 - latitude / np.pi)
        vertical = vertical_full - self.crop_top
        horizontal = np.mod(horizontal, self.width)
        uv = np.column_stack((horizontal, vertical))
        valid = self._valid_mask(uv, ranges)
        return Projection(uv=uv, valid=valid, range_m=ranges)

    def unproject(self, uv: FloatArray) -> FloatArray:
        """Turn valid image coordinates into unit camera-frame directions."""
        pixels = np.asarray(uv, dtype=np.float64)
        if pixels.ndim != 2 or pixels.shape[1] != 2:
            raise ValueError("uv must have shape (N, 2)")
        if not np.all(self._pixels_in_bounds(pixels)):
            raise ValueError("uv contains pixels outside the image")
        longitude = (pixels[:, 0] / self.width - 0.5) * 2.0 * np.pi
        vertical_full = pixels[:, 1] + self.crop_top
        latitude = (0.5 - vertical_full / self.projection_height) * np.pi
        return spherical_to_cartesian(np.column_stack((longitude, latitude)))

    def _valid_mask(self, uv: FloatArray, ranges: FloatArray) -> np.ndarray:
        """Identify projectable points without wrapping vertically."""
        finite = np.all(np.isfinite(uv), axis=1) & np.isfinite(ranges)
        return finite & (ranges > self.minimum_range_m) & self._pixels_in_bounds(uv)

    def _pixels_in_bounds(self, uv: FloatArray) -> np.ndarray:
        """Return whether each UV coordinate lies inside the image."""
        horizontal = uv[:, 0]
        vertical = uv[:, 1]
        horizontal_valid = (horizontal >= 0.0) & (horizontal < self.width)
        vertical_valid = (vertical >= 0.0) & (vertical < self.height)
        return horizontal_valid & vertical_valid
