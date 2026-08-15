"""Tests for HELVIPAD calibration normalization."""

import json
from pathlib import Path

import numpy as np
import pytest

from spherical_camera_sensor_fusion.datasets.calibration import (
    OPTICAL_FROM_HELVIPAD,
    load_calibration,
    normalize_helvipad_calibration,
    parse_helvipad_calibration,
)


def test_parse_repairs_two_known_missing_commas() -> None:
    """The published upstream formatting problem should be repaired."""
    malformed = (
        "{\n"
        '"stereo_baseline": 19.1\n'
        '"lidar_camera_baseline": 45.0\n'
        '"extrinsic_parameters": {}\n'
        "}"
    )

    normalized = normalize_helvipad_calibration(malformed)

    assert json.loads(normalized)["stereo_baseline"] == 19.1


def test_parse_does_not_hide_unknown_corruption() -> None:
    """Only the known upstream problem should receive special handling."""
    with pytest.raises(ValueError, match="unknown"):
        parse_helvipad_calibration("{not json")


def test_load_calibration_converts_native_axes_to_optical(tmp_path: Path) -> None:
    """HELVIPAD native XYZ should become right, down, and forward."""
    path = tmp_path / "calibration.json"
    values = {
        "extrinsic_parameters": {
            "back_lens": {
                "rotation_matrix": np.eye(3).tolist(),
                "translation_vector": [0.0, 0.0, 0.0],
            }
        }
    }
    path.write_text(json.dumps(values), encoding="utf-8")

    calibration = load_calibration(path)

    np.testing.assert_allclose(calibration.camera_from_lidar, OPTICAL_FROM_HELVIPAD)
