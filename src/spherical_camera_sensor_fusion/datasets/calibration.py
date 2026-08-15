"""Calibration parsing for the HELVIPAD dataset."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from spherical_camera_sensor_fusion.geometry.transforms import make_transform
from spherical_camera_sensor_fusion.models import Calibration

KNOWN_MISSING_COMMAS = (
    (r'("stereo_baseline"\s*:\s*19\.1)(\s*\n)', r"\1,\2"),
    (r'("lidar_camera_baseline"\s*:\s*45\.0)(\s*\n)', r"\1,\2"),
)
OPTICAL_FROM_HELVIPAD = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def parse_helvipad_calibration(text: str) -> dict[str, Any]:
    """Parse calibration text, repairing two known upstream separators."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = _repair_known_commas(text)
        return json.loads(repaired)


def normalize_helvipad_calibration(text: str) -> str:
    """Return canonical, valid JSON for the published calibration values."""
    calibration = parse_helvipad_calibration(text)
    return json.dumps(calibration, indent=2, sort_keys=True) + "\n"


def load_calibration(path: Path, lens: str = "back_lens") -> Calibration:
    """Load a LiDAR-to-optical-camera transform for one HELVIPAD lens."""
    content = path.read_text(encoding="utf-8")
    values = parse_helvipad_calibration(content)
    parameters = _lens_parameters(values, lens)
    rotation = np.asarray(parameters["rotation_matrix"], dtype=np.float64)
    translation = np.asarray(parameters["translation_vector"], dtype=np.float64)
    native_from_lidar = make_transform(rotation, translation)
    return Calibration(
        camera_from_lidar=OPTICAL_FROM_HELVIPAD @ native_from_lidar,
    )


def _repair_known_commas(text: str) -> str:
    """Repair only the two separators missing in the upstream file."""
    repaired = text
    replacement_count = 0
    for pattern, replacement in KNOWN_MISSING_COMMAS:
        repaired, count = re.subn(pattern, replacement, repaired, count=1)
        replacement_count += count
    if replacement_count != len(KNOWN_MISSING_COMMAS):
        raise ValueError("calibration is invalid for an unknown reason")
    return repaired


def _lens_parameters(values: dict[str, Any], lens: str) -> dict[str, Any]:
    """Return a validated mapping for the requested lens."""
    extrinsics = values.get("extrinsic_parameters")
    if not isinstance(extrinsics, dict) or lens not in extrinsics:
        raise ValueError(f"calibration does not contain lens {lens!r}")
    parameters = extrinsics[lens]
    if not isinstance(parameters, dict):
        raise ValueError(f"calibration lens {lens!r} is malformed")
    required = {"rotation_matrix", "translation_vector"}
    if not required.issubset(parameters):
        raise ValueError(f"calibration lens {lens!r} is incomplete")
    return parameters
