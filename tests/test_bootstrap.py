"""Tests for automatic HELVIPAD frame pairing."""

import pytest

from tools.bootstrap_data import select_frames


def test_select_frames_pairs_matching_recording_and_stem() -> None:
    """Image paths should deterministically produce matching PCD paths."""
    metadata = (
        "images_top,images_bottom\n"
        "train/images_top/recording/0001.jpg,"
        "train/images_bottom/recording/0001.jpg\n"
        "train/images_top/recording/0002.jpg,"
        "train/images_bottom/recording/0002.jpg\n"
    )
    frames = select_frames(metadata, 2, "bottom")

    assert frames[0].image_path.endswith("images_bottom/recording/0001.jpg")
    assert frames[0].lidar_path.endswith("LiDAR_pcd/recording/0001.pcd")


def test_select_frames_reports_short_recording() -> None:
    """Requesting more pairs than exist should produce a useful failure."""
    metadata = (
        "images_top,images_bottom\n"
        "train/images_top/recording/0001.jpg,"
        "train/images_bottom/recording/0001.jpg\n"
    )
    with pytest.raises(ValueError, match="requested 2"):
        select_frames(metadata, 2, "bottom")
