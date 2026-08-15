"""Compare projected LiDAR against HELVIPAD's published depth maps.

HELVIPAD stores one sparse depth map per frame, built by projecting the same
LiDAR sweep into the same equirectangular image. Reproducing those pixels is
therefore an independent check on the extrinsic, the spherical model, and the
panorama crop, rather than a check on this project's own assumptions.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spherical_camera_sensor_fusion.imaging import read_unchanged_image
from spherical_camera_sensor_fusion.models import FloatArray, Projection

DEPTH_SCALE = 256.0
DEPTH_TOLERANCE_M = 0.05
SEARCH_RADIUS_PX = 1
MAX_MEDIAN_ERROR_M = 0.05
MAX_PIXEL_BIAS = 0.25
MIN_MATCHED_FRACTION = 0.5


@dataclass(frozen=True)
class DepthAgreement:
    """How closely a projection reproduces a published depth map."""

    point_count: int
    reference_count: int
    matched_fraction: float
    exact_pixel_fraction: float
    median_error_m: float
    horizontal_bias_px: float
    vertical_bias_px: float

    @property
    def passed(self) -> bool:
        """Report whether every agreement threshold is satisfied."""
        return (
            self.matched_fraction >= MIN_MATCHED_FRACTION
            and self.median_error_m <= MAX_MEDIAN_ERROR_M
            and abs(self.horizontal_bias_px) <= MAX_PIXEL_BIAS
            and abs(self.vertical_bias_px) <= MAX_PIXEL_BIAS
        )


def load_reference_depth(path: Path) -> FloatArray:
    """Load a published depth map as metres, with zero marking no return."""
    image = read_unchanged_image(path)
    if image is None:
        raise ValueError(f"could not load depth map: {path}")
    if image.ndim != 2:
        raise ValueError("depth map must be a single-channel image")
    return image.astype(np.float64) / DEPTH_SCALE


def compare_with_reference(
    projection: Projection,
    reference: FloatArray,
) -> DepthAgreement:
    """Measure how well projected points land on published depth pixels."""
    uv = projection.uv[projection.valid]
    ranges = projection.range_m[projection.valid]
    columns = np.floor(uv[:, 0]).astype(np.int64)
    rows = np.floor(uv[:, 1]).astype(np.int64)
    offsets, errors = _nearest_matching_pixel(reference, columns, rows, ranges)
    matched = errors <= DEPTH_TOLERANCE_M
    return _summarize(projection, reference, offsets[matched], errors[matched])


def _summarize(
    projection: Projection,
    reference: FloatArray,
    offsets: np.ndarray,
    errors: FloatArray,
) -> DepthAgreement:
    """Build an agreement report from matched offsets and depth errors."""
    valid_count = int(projection.valid.sum())
    matched_count = offsets.shape[0]
    exact = float(np.mean(np.all(offsets == 0, axis=1))) if matched_count else 0.0
    return DepthAgreement(
        point_count=valid_count,
        reference_count=int(np.count_nonzero(reference)),
        matched_fraction=matched_count / valid_count if valid_count else 0.0,
        exact_pixel_fraction=exact,
        median_error_m=float(np.median(errors)) if matched_count else float("inf"),
        horizontal_bias_px=float(np.mean(offsets[:, 0])) if matched_count else 0.0,
        vertical_bias_px=float(np.mean(offsets[:, 1])) if matched_count else 0.0,
    )


def _nearest_matching_pixel(
    reference: FloatArray,
    columns: np.ndarray,
    rows: np.ndarray,
    ranges: FloatArray,
) -> tuple[np.ndarray, FloatArray]:
    """Find the closest-depth reference pixel near each projected point."""
    best_offsets = np.zeros((ranges.shape[0], 2), dtype=np.int64)
    best_errors = np.full(ranges.shape[0], np.inf)
    span = range(-SEARCH_RADIUS_PX, SEARCH_RADIUS_PX + 1)
    for vertical_offset in span:
        for horizontal_offset in span:
            errors = _depth_error(
                reference,
                (columns + horizontal_offset, rows + vertical_offset),
                ranges,
            )
            improved = errors < best_errors
            best_errors[improved] = errors[improved]
            best_offsets[improved] = (horizontal_offset, vertical_offset)
    return best_offsets, best_errors


def _depth_error(
    reference: FloatArray,
    pixels: tuple[np.ndarray, np.ndarray],
    ranges: FloatArray,
) -> FloatArray:
    """Return per-point depth error, or infinity where no reference exists."""
    height, width = reference.shape
    columns, rows = pixels
    inside = (rows >= 0) & (rows < height)
    sampled = reference[np.clip(rows, 0, height - 1), columns % width]
    available = inside & (sampled > 0.0)
    return np.where(available, np.abs(sampled - ranges), np.inf)
