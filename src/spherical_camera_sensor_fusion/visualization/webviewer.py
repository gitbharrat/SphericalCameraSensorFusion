"""Standalone WebGL viewer for colorized point clouds."""

import base64
from pathlib import Path

import numpy as np

from spherical_camera_sensor_fusion.models import ColorizedCloud, FloatArray
from spherical_camera_sensor_fusion.visualization.colors import range_colors

TEMPLATE_PATH = Path(__file__).with_name("viewer.html")
RANGE_PERCENTILE = 99.0


def save_web_viewer(
    cloud: ColorizedCloud,
    path: Path,
    title: str = "Spherical Camera Sensor Fusion",
) -> Path:
    """Write a self-contained HTML page that renders the cloud in 3D."""
    xyz, rgb = _validate_cloud(cloud)
    ranges = np.linalg.norm(xyz, axis=1)
    replacements = {
        "__TITLE__": _escape(title),
        "__POINT_COUNT__": str(xyz.shape[0]),
        "__MAX_RANGE__": str(_display_range(ranges)),
        "__XYZ_B64__": _encode(xyz.astype(np.float32)),
        "__RGB_B64__": _encode(rgb),
        "__RANGE_RGB_B64__": _encode(range_colors(ranges)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render(replacements), encoding="utf-8")
    return path


def _render(replacements: dict[str, str]) -> str:
    """Substitute every placeholder in the viewer template."""
    page = TEMPLATE_PATH.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        if placeholder not in page:
            raise ValueError(f"viewer template has no {placeholder} placeholder")
        page = page.replace(placeholder, value)
    return page


def _encode(values: np.ndarray) -> str:
    """Encode a contiguous array as base64 for embedding in the page."""
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode("ascii")


def _display_range(ranges: FloatArray) -> int:
    """Choose a slider maximum that excludes distant outliers."""
    if ranges.size == 0:
        return 1
    return max(1, int(np.ceil(np.percentile(ranges, RANGE_PERCENTILE))))


def _escape(title: str) -> str:
    """Escape the characters that would break out of HTML text."""
    for character, entity in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;")):
        title = title.replace(character, entity)
    return title


def _validate_cloud(cloud: ColorizedCloud) -> tuple[FloatArray, np.ndarray]:
    """Return validated point and color arrays for one cloud."""
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("cloud points must have shape (N, 3)")
    if xyz.shape[0] == 0 or not np.all(np.isfinite(xyz)):
        raise ValueError("cloud points must be non-empty and finite")
    rgb = np.asarray(cloud.rgb)
    if rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        raise ValueError("cloud colors must be uint8 with shape (N, 3)")
    return xyz, rgb
