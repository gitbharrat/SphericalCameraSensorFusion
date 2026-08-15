"""Shared data models for the fusion pipeline."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class Calibration:
    """Rigid transform from the LiDAR frame to the camera frame."""

    camera_from_lidar: FloatArray


@dataclass(frozen=True)
class Frame:
    """One synchronized image and LiDAR observation."""

    image: ImageArray
    points_lidar: FloatArray
    calibration: Calibration
    frame_id: str


@dataclass(frozen=True)
class Projection:
    """Projected pixel coordinates and their validity information."""

    uv: FloatArray
    valid: NDArray[np.bool_]
    range_m: FloatArray


@dataclass(frozen=True)
class ColorizedCloud:
    """LiDAR geometry with one RGB color per retained point."""

    xyz: FloatArray
    rgb: ImageArray


@dataclass(frozen=True)
class FusionResult:
    """Intermediate and final values produced for one frame."""

    points_camera: FloatArray
    projection: Projection
    colors: ImageArray
    cloud: ColorizedCloud
