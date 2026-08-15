"""Tests for dependency-light PCD loading."""

from pathlib import Path

import numpy as np

from spherical_camera_sensor_fusion.datasets.pcd import load_xyz_pcd


def test_load_ascii_pcd_selects_xyz_fields(tmp_path: Path) -> None:
    """The reader should extract XYZ even when another field is present."""
    path = tmp_path / "points.pcd"
    path.write_text(
        _header("x intensity y z", "4 4 4 4", "F F F F", 2, "ascii")
        + "1 99 2 3\n4 88 5 6\n",
        encoding="ascii",
    )

    points = load_xyz_pcd(path)

    np.testing.assert_allclose(points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_load_binary_pcd_reads_float32_points(tmp_path: Path) -> None:
    """The reader should decode HELVIPAD's binary XYZ representation."""
    path = tmp_path / "points.pcd"
    points = np.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]], dtype="<f4")
    path.write_bytes(
        _header("x y z", "4 4 4", "F F F", 2, "binary").encode("ascii")
        + points.tobytes()
    )

    loaded = load_xyz_pcd(path)

    np.testing.assert_allclose(loaded, points)


def _header(fields: str, sizes: str, types: str, count: int, encoding: str) -> str:
    """Build a small valid PCD header for a test payload."""
    field_count = len(fields.split())
    counts = " ".join(["1"] * field_count)
    return (
        "VERSION 0.7\n"
        f"FIELDS {fields}\n"
        f"SIZE {sizes}\n"
        f"TYPE {types}\n"
        f"COUNT {counts}\n"
        f"WIDTH {count}\n"
        "HEIGHT 1\n"
        f"POINTS {count}\n"
        f"DATA {encoding}\n"
    )
