"""PLY export and dependency-light point-cloud previews."""

import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from spherical_camera_sensor_fusion.imaging import draw_filled_circle
from spherical_camera_sensor_fusion.models import ColorizedCloud, FloatArray, ImageArray
from spherical_camera_sensor_fusion.visualization.colors import range_colors
from spherical_camera_sensor_fusion.visualization.overlay import write_rgb_image

_PREVIEW_ROTATION = np.array(
    [
        [0.70710678, -0.70710678, 0.0],
        [0.35355339, 0.35355339, -0.86602540],
        [0.61237244, 0.61237244, 0.5],
    ],
    dtype=np.float64,
)


def save_ply(cloud: ColorizedCloud, path: Path) -> None:
    """Write an XYZRGB cloud as binary little-endian PLY."""
    _validate_cloud(cloud)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _ply_header(cloud.xyz.shape[0]).encode("ascii")
    records = np.empty(cloud.xyz.shape[0], dtype=_ply_dtype())
    for column, name in enumerate(("x", "y", "z")):
        records[name] = cloud.xyz[:, column].astype(np.float32)
    for column, name in enumerate(("red", "green", "blue")):
        records[name] = cloud.rgb[:, column]
    with path.open("wb") as stream:
        stream.write(header)
        records.tofile(stream)


def save_point_cloud_preview(
    points: FloatArray,
    path: Path,
    colors: ImageArray | None = None,
) -> None:
    """Render an isometric static preview without requiring Open3D."""
    xyz = _validate_points(points)
    rgb = _preview_colors(xyz, colors)
    canvas = _render_preview(xyz, rgb)
    write_rgb_image(path, canvas)


def show_point_cloud(cloud: ColorizedCloud) -> None:
    """Open an interactive Open3D viewer when the optional extra is installed."""
    _validate_cloud(cloud)
    open3d = _load_open3d()
    geometry = open3d.geometry.PointCloud()
    geometry.points = open3d.utility.Vector3dVector(cloud.xyz)
    geometry.colors = open3d.utility.Vector3dVector(cloud.rgb / 255.0)
    open3d.visualization.draw_geometries([geometry])


def _load_open3d() -> ModuleType:
    """Import Open3D lazily and explain how to install it."""
    try:
        return importlib.import_module("open3d")
    except ModuleNotFoundError as error:
        message = "Open3D is optional; use Python 3.12 and install '.[viewer]'"
        raise RuntimeError(message) from error


def _ply_header(point_count: int) -> str:
    """Return a standard binary XYZRGB PLY header."""
    return (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {point_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )


def _ply_dtype() -> np.dtype:
    """Return the structured dtype used by binary PLY output."""
    return np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )


def _render_preview(points: FloatArray, colors: ImageArray) -> ImageArray:
    """Orthographically render points after an isometric rotation."""
    width, height = 1280, 720
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    centered = points - np.median(points, axis=0)
    rotated = centered @ _PREVIEW_ROTATION.T
    pixel_coordinates = _scale_to_canvas(rotated[:, :2], width, height)
    order = np.argsort(rotated[:, 2])[::-1]
    for index in order:
        horizontal, vertical = pixel_coordinates[index]
        color = tuple(int(channel) for channel in colors[index])
        draw_filled_circle(canvas, (horizontal, vertical), 1, color)
    return canvas


def _scale_to_canvas(points: FloatArray, width: int, height: int) -> np.ndarray:
    """Scale centered 2D points into a canvas with margins."""
    if points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.int64)
    extent = np.percentile(np.abs(points), 98.0, axis=0)
    extent = np.maximum(extent, sys.float_info.epsilon)
    scale = min((width * 0.45) / extent[0], (height * 0.45) / extent[1])
    pixels = points * scale
    pixels[:, 0] += width / 2.0
    pixels[:, 1] = height / 2.0 - pixels[:, 1]
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)
    return np.rint(pixels).astype(np.int64)


def _preview_colors(points: FloatArray, colors: ImageArray | None) -> ImageArray:
    """Return supplied colors or range colors for a preview."""
    if colors is None:
        return range_colors(np.linalg.norm(points, axis=1))
    rgb = np.asarray(colors)
    if rgb.shape != points.shape or rgb.dtype != np.uint8:
        raise ValueError("colors must be uint8 with shape (N, 3)")
    return rgb


def _validate_points(points: FloatArray) -> FloatArray:
    """Return a finite, non-empty XYZ array."""
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if xyz.shape[0] == 0 or not np.all(np.isfinite(xyz)):
        raise ValueError("points must be non-empty and finite")
    return xyz


def _validate_cloud(cloud: ColorizedCloud) -> None:
    """Validate aligned point and color arrays."""
    points = _validate_points(cloud.xyz)
    if cloud.rgb.shape != points.shape or cloud.rgb.dtype != np.uint8:
        raise ValueError("cloud colors must be uint8 with shape (N, 3)")
