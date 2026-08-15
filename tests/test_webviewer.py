"""Tests for the standalone interactive point-cloud viewer."""

import base64
from pathlib import Path

import numpy as np
import pytest

from spherical_camera_sensor_fusion.models import ColorizedCloud
from spherical_camera_sensor_fusion.visualization.webviewer import save_web_viewer


def _cloud(count: int = 4) -> ColorizedCloud:
    """Build a small colorized cloud spread over a few metres."""
    xyz = np.arange(count * 3, dtype=np.float64).reshape(count, 3)
    rgb = np.full((count, 3), 200, dtype=np.uint8)
    return ColorizedCloud(xyz=xyz, rgb=rgb)


def test_viewer_is_self_contained(tmp_path: Path) -> None:
    """The page must render offline, without requesting any other host."""
    page = save_web_viewer(_cloud(), tmp_path / "viewer.html").read_text("utf-8")

    assert "https://" not in page
    assert "<canvas id=\"scene\">" in page
    assert "__XYZ_B64__" not in page


def test_viewer_embeds_recoverable_geometry(tmp_path: Path) -> None:
    """Embedded coordinates should decode back to the original points."""
    cloud = _cloud()
    page = save_web_viewer(cloud, tmp_path / "viewer.html").read_text("utf-8")

    encoded = page.split('xyz: "')[1].split('"')[0]
    decoded = np.frombuffer(base64.b64decode(encoded), dtype=np.float32)

    np.testing.assert_allclose(decoded.reshape(-1, 3), cloud.xyz, rtol=1e-6)


def test_viewer_escapes_its_title(tmp_path: Path) -> None:
    """A title must not be able to inject markup into the page."""
    cloud = _cloud()

    page = save_web_viewer(cloud, tmp_path / "viewer.html", "<script>").read_text(
        "utf-8"
    )

    assert "<title>&lt;script&gt;</title>" in page


def test_viewer_rejects_mismatched_colors(tmp_path: Path) -> None:
    """Colors that do not align with the points are a programming error."""
    cloud = ColorizedCloud(
        xyz=np.zeros((3, 3)),
        rgb=np.zeros((2, 3), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="uint8"):
        save_web_viewer(cloud, tmp_path / "viewer.html")


def test_viewer_rejects_an_empty_cloud(tmp_path: Path) -> None:
    """An empty cloud has nothing to display and no framing distance."""
    cloud = ColorizedCloud(
        xyz=np.zeros((0, 3)),
        rgb=np.zeros((0, 3), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="non-empty"):
        save_web_viewer(cloud, tmp_path / "viewer.html")
