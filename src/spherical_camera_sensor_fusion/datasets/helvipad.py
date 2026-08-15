"""Local HELVIPAD subset loader."""

import json
from pathlib import Path
from typing import Any

from spherical_camera_sensor_fusion.camera.equirectangular import (
    EquirectangularCamera,
)
from spherical_camera_sensor_fusion.datasets.calibration import load_calibration
from spherical_camera_sensor_fusion.datasets.pcd import load_xyz_pcd
from spherical_camera_sensor_fusion.imaging import bgr_to_rgb, read_bgr_image
from spherical_camera_sensor_fusion.models import Frame, ImageArray


class HelvipadDataset:
    """Read automatically paired frames from a local HELVIPAD manifest."""

    def __init__(self, root: Path | str, lens: str = "back_lens") -> None:
        self.root = Path(root).resolve()
        self._manifest = _read_manifest(self.root / "manifest.json")
        self._frames = _frame_records(self._manifest)
        calibration_path = self.root / _string_value(
            self._manifest,
            "calibration",
        )
        self._calibration = load_calibration(calibration_path, lens)

    def __len__(self) -> int:
        """Return the number of downloaded frame pairs."""
        return len(self._frames)

    def __getitem__(self, index: int) -> Frame:
        """Load one image and point cloud by manifest position."""
        record = self._frames[index]
        image_path = self._local_path(_string_value(record, "image"))
        lidar_path = self._local_path(_string_value(record, "lidar"))
        return Frame(
            image=_load_rgb_image(image_path),
            points_lidar=load_xyz_pcd(lidar_path),
            calibration=self._calibration,
            frame_id=_string_value(record, "id"),
        )

    @property
    def camera_name(self) -> str:
        """Return which HELVIPAD camera this subset was built from."""
        return _string_value(self._manifest, "camera")

    def reference_depth_path(self, index: int) -> Path:
        """Return the published depth map paired with one frame."""
        record = self._frames[index]
        if "reference_depth" not in record:
            raise ValueError("manifest predates depth maps; re-run bootstrap_data")
        return self._local_path(_string_value(record, "reference_depth"))

    def camera(self) -> EquirectangularCamera:
        """Build the camera model recorded by the bootstrapper."""
        projection = self._manifest.get("projection")
        if not isinstance(projection, dict):
            raise ValueError("manifest projection must be an object")
        return EquirectangularCamera(
            width=_integer_value(projection, "width"),
            height=_integer_value(projection, "height"),
            full_height=_integer_value(projection, "full_height"),
            crop_top=_integer_value(projection, "crop_top"),
        )

    def _local_path(self, relative_path: str) -> Path:
        """Resolve a manifest path without allowing it to escape the root."""
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("manifest path escapes the dataset root")
        return path


def _load_rgb_image(path: Path) -> ImageArray:
    """Load an image and explicitly convert OpenCV BGR into RGB."""
    image_bgr = read_bgr_image(path)
    if image_bgr is None:
        raise ValueError(f"could not load image: {path}")
    return bgr_to_rgb(image_bgr)


def _read_manifest(path: Path) -> dict[str, Any]:
    """Read and minimally validate a local dataset manifest."""
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        message = f"manifest not found at {path}; run tools/bootstrap_data.py"
        raise FileNotFoundError(message) from error
    if not isinstance(values, dict):
        raise ValueError("manifest root must be an object")
    if values.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema")
    return values


def _frame_records(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return frame records from a manifest."""
    records = manifest.get("frames")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest must contain at least one frame")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("manifest frames must be objects")
    return records


def _string_value(values: dict[str, Any], key: str) -> str:
    """Return a required string value."""
    value = values.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"manifest {key!r} must be a non-empty string")
    return value


def _integer_value(values: dict[str, Any], key: str) -> int:
    """Return a required integer value."""
    value = values.get(key)
    if not isinstance(value, int):
        raise ValueError(f"manifest {key!r} must be an integer")
    return value
