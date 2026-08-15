"""Periodic bilinear sampling for equirectangular images."""

import numpy as np

from spherical_camera_sensor_fusion.models import FloatArray, ImageArray, Projection


class BilinearSampler:
    """Sample RGB images while respecting their horizontal seam."""

    def sample(self, image: ImageArray, uv: FloatArray) -> FloatArray:
        """Return bilinearly interpolated RGB values for UV coordinates."""
        rgb_image = _validate_image(image)
        pixels = _validate_pixels(uv, rgb_image.shape[:2])
        if pixels.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
        x_value = np.mod(pixels[:, 0], rgb_image.shape[1])
        y_value = pixels[:, 1]
        x_floor = np.floor(x_value).astype(np.int64)
        y_floor = np.floor(y_value).astype(np.int64)
        x_next = (x_floor + 1) % rgb_image.shape[1]
        y_next = np.minimum(y_floor + 1, rgb_image.shape[0] - 1)
        x_weight = (x_value - x_floor)[:, np.newaxis]
        y_weight = (y_value - y_floor)[:, np.newaxis]
        top = _interpolate(
            rgb_image[y_floor, x_floor],
            rgb_image[y_floor, x_next],
            x_weight,
        )
        bottom = _interpolate(
            rgb_image[y_next, x_floor],
            rgb_image[y_next, x_next],
            x_weight,
        )
        return _interpolate(top, bottom, y_weight)

    def sample_projection(
        self,
        image: ImageArray,
        projection: Projection,
    ) -> ImageArray:
        """Sample valid projected pixels into an array aligned with all points."""
        colors = np.zeros((projection.uv.shape[0], 3), dtype=np.uint8)
        sampled = self.sample(image, projection.uv[projection.valid])
        colors[projection.valid] = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
        return colors


def _interpolate(
    first: FloatArray,
    second: FloatArray,
    weight: FloatArray,
) -> FloatArray:
    """Linearly interpolate values using one weight per row."""
    return first * (1.0 - weight) + second * weight


def _validate_image(image: ImageArray) -> ImageArray:
    """Return a validated RGB image."""
    values = np.asarray(image)
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("image dimensions must be positive")
    return values


def _validate_pixels(uv: FloatArray, image_shape: tuple[int, int]) -> FloatArray:
    """Return finite UV values whose vertical coordinate is in bounds."""
    pixels = np.asarray(uv, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("uv must have shape (N, 2)")
    if not np.all(np.isfinite(pixels)):
        raise ValueError("uv must contain finite values")
    height, _ = image_shape
    vertical = pixels[:, 1]
    if np.any((vertical < 0.0) | (vertical >= height)):
        raise ValueError("vertical coordinates must lie inside the image")
    return pixels
