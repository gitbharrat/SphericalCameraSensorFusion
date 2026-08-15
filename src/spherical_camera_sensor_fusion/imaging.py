"""Small, explicit boundary around OpenCV's dynamic Python extension."""

from pathlib import Path
from typing import Callable, cast

import cv2
import numpy as np

from spherical_camera_sensor_fusion.models import ImageArray


def read_bgr_image(path: Path) -> ImageArray | None:
    """Read a color image in OpenCV's native BGR order."""
    image_reader = _function("imread")
    read_mode = int(getattr(cv2, "IMREAD_COLOR"))
    image = image_reader(str(path), read_mode)
    if image is None:
        return None
    return np.asarray(image, dtype=np.uint8)


def read_unchanged_image(path: Path) -> np.ndarray | None:
    """Read an image keeping its original depth and channel count."""
    image_reader = _function("imread")
    read_mode = int(getattr(cv2, "IMREAD_UNCHANGED"))
    image = image_reader(str(path), read_mode)
    if image is None:
        return None
    return np.asarray(image)


def write_bgr_image(path: Path, image: ImageArray) -> bool:
    """Write an image already expressed in BGR channel order."""
    image_writer = _function("imwrite")
    return bool(image_writer(str(path), image))


def bgr_to_rgb(image: ImageArray) -> ImageArray:
    """Convert a BGR image into RGB."""
    return _convert_color(image, "COLOR_BGR2RGB")


def rgb_to_bgr(image: ImageArray) -> ImageArray:
    """Convert an RGB image into BGR."""
    return _convert_color(image, "COLOR_RGB2BGR")


def apply_turbo_colormap(grayscale: ImageArray) -> ImageArray:
    """Map a single-channel image to RGB Turbo colors."""
    color_mapper = _function("applyColorMap")
    color_map = int(getattr(cv2, "COLORMAP_TURBO"))
    colors_bgr = color_mapper(grayscale, color_map)
    return bgr_to_rgb(np.asarray(colors_bgr, dtype=np.uint8))


def draw_filled_circle(
    image: ImageArray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
) -> None:
    """Draw one anti-aliased filled circle in place."""
    circle = _function("circle")
    line_type = int(getattr(cv2, "LINE_AA"))
    circle(image, center, radius, color, -1, line_type)


def draw_text(
    image: ImageArray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw one anti-aliased text layer in place."""
    text_writer = _function("putText")
    font = int(getattr(cv2, "FONT_HERSHEY_SIMPLEX"))
    line_type = int(getattr(cv2, "LINE_AA"))
    text_writer(image, text, origin, font, 1.0, color, thickness, line_type)


def _convert_color(image: ImageArray, conversion_name: str) -> ImageArray:
    """Apply one named OpenCV color conversion."""
    color_converter = _function("cvtColor")
    conversion = int(getattr(cv2, conversion_name))
    converted = color_converter(image, conversion)
    return np.asarray(converted, dtype=np.uint8)


def _function(name: str) -> Callable:
    """Return a callable exported by the dynamic OpenCV module."""
    function = getattr(cv2, name)
    if not callable(function):
        raise RuntimeError(f"cv2.{name} is not callable")
    return cast(Callable, function)
