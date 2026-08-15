"""Color mapping for scalar point-cloud values."""

import sys

import numpy as np

from spherical_camera_sensor_fusion.imaging import apply_turbo_colormap
from spherical_camera_sensor_fusion.models import FloatArray, ImageArray


def range_colors(ranges: FloatArray) -> ImageArray:
    """Map ranges to perceptually ordered RGB colors."""
    values = np.asarray(ranges, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("ranges must have shape (N,)")
    if values.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("ranges must contain a finite value")
    lower, upper = np.percentile(finite, [5.0, 95.0])
    normalized = _normalize(values, float(lower), float(upper))
    grayscale = np.rint(normalized * 255.0).astype(np.uint8)[:, np.newaxis]
    return apply_turbo_colormap(grayscale).reshape(-1, 3)


def _normalize(values: FloatArray, lower: float, upper: float) -> FloatArray:
    """Normalize values into a clipped zero-to-one interval."""
    span = upper - lower
    if span <= sys.float_info.epsilon:
        return np.full_like(values, 0.5)
    return np.clip((values - lower) / span, 0.0, 1.0)
