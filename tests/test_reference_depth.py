"""Tests for agreement with HELVIPAD's published depth maps."""

from pathlib import Path

import numpy as np
import pytest

from spherical_camera_sensor_fusion.imaging import write_bgr_image
from spherical_camera_sensor_fusion.models import Projection
from spherical_camera_sensor_fusion.validation.reference_depth import (
    DEPTH_SCALE,
    compare_with_reference,
    load_reference_depth,
)


def _projection(uv: list[list[float]], ranges: list[float]) -> Projection:
    """Build a fully valid projection for a handful of points."""
    return Projection(
        uv=np.array(uv, dtype=np.float64),
        valid=np.ones(len(ranges), dtype=np.bool_),
        range_m=np.array(ranges, dtype=np.float64),
    )


def test_load_reference_depth_converts_counts_to_metres(tmp_path: Path) -> None:
    """Published depth is stored as unsigned counts of 1/256 of a metre."""
    path = tmp_path / "reference_depth.png"
    stored = np.array([[0, 256], [512, 1280]], dtype=np.uint16)
    assert write_bgr_image(path, stored)

    depth = load_reference_depth(path)

    np.testing.assert_allclose(depth, [[0.0, 1.0], [2.0, 5.0]])


def test_matching_projection_reports_no_bias() -> None:
    """A projection that reproduces the reference should pass every check."""
    reference = np.zeros((4, 8))
    reference[2, 3] = 5.0
    reference[1, 6] = 9.0

    agreement = compare_with_reference(
        _projection([[3.4, 2.6], [6.1, 1.2]], [5.0, 9.0]),
        reference,
    )

    assert agreement.matched_fraction == pytest.approx(1.0)
    assert agreement.exact_pixel_fraction == pytest.approx(1.0)
    assert agreement.median_error_m == pytest.approx(0.0)
    assert agreement.horizontal_bias_px == pytest.approx(0.0)
    assert agreement.vertical_bias_px == pytest.approx(0.0)
    assert agreement.passed


def test_shifted_projection_reports_pixel_bias() -> None:
    """A one-pixel vertical error should be measured, not hidden."""
    reference = np.zeros((4, 8))
    reference[2, 3] = 5.0

    agreement = compare_with_reference(_projection([[3.4, 1.6]], [5.0]), reference)

    assert agreement.vertical_bias_px == pytest.approx(1.0)
    assert agreement.exact_pixel_fraction == pytest.approx(0.0)
    assert not agreement.passed


def test_unmatched_projection_fails() -> None:
    """Points with no nearby reference depth must not count as agreement."""
    reference = np.zeros((4, 8))
    reference[2, 3] = 5.0

    agreement = compare_with_reference(_projection([[3.4, 2.6]], [40.0]), reference)

    assert agreement.matched_fraction == pytest.approx(0.0)
    assert not agreement.passed


def test_horizontal_search_crosses_the_seam() -> None:
    """The reference lookup must wrap across the panorama seam."""
    reference = np.zeros((4, 8))
    reference[2, 7] = 5.0

    agreement = compare_with_reference(_projection([[0.4, 2.6]], [5.0]), reference)

    assert agreement.matched_fraction == pytest.approx(1.0)
    assert agreement.horizontal_bias_px == pytest.approx(-1.0)


def test_depth_scale_matches_published_encoding() -> None:
    """HELVIPAD's depth PNGs use a fixed 1/256 metre quantisation."""
    assert DEPTH_SCALE == 256.0
