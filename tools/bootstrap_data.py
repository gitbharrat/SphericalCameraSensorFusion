#!/usr/bin/env python3
"""Download a small, automatically paired HELVIPAD subset."""

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Sequence
from urllib.parse import quote
from urllib.request import urlopen

from spherical_camera_sensor_fusion.datasets.calibration import (
    normalize_helvipad_calibration,
)
from spherical_camera_sensor_fusion.datasets.pcd import load_xyz_pcd
from spherical_camera_sensor_fusion.imaging import read_bgr_image, write_bgr_image

REPOSITORY = "chcorbi/helvipad"
REVISION = "main"
BASE_URL = f"https://huggingface.co/datasets/{REPOSITORY}"
DEFAULT_OUTPUT = Path("data/helvipad")


@dataclass(frozen=True)
class RemoteFrame:
    """One matched image, LiDAR, and reference depth file in the dataset."""

    image_path: str
    lidar_path: str
    depth_path: str
    recording: str
    source_stem: str


def bootstrap(
    output: Path,
    count: int = 10,
    split: str = "train",
    camera: str = "bottom",
    recording: str | None = None,
) -> Path:
    """Download, validate, and describe a small HELVIPAD subset."""
    _validate_options(count, split, camera)
    output.mkdir(parents=True, exist_ok=True)
    calibration_path = _download_calibration(output)
    metadata_text = _fetch_text(_raw_url(f"{split}/metadata.csv"))
    frames = select_frames(metadata_text, count, camera, recording)
    records = _download_frames(frames, output)
    projection = _projection_metadata(records, output)
    manifest = _build_manifest(
        split,
        camera,
        calibration_path.name,
        records,
        projection,
    )
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def select_frames(
    metadata_text: str,
    count: int,
    camera: str,
    recording: str | None = None,
) -> list[RemoteFrame]:
    """Select matching image/LiDAR paths from official split metadata."""
    column = f"images_{camera}"
    rows = csv.DictReader(StringIO(metadata_text))
    if rows.fieldnames is None or column not in rows.fieldnames:
        raise ValueError(f"metadata has no {column!r} column")
    candidates = (_remote_frame(row[column], camera) for row in rows)
    selected = [
        frame
        for frame in candidates
        if recording is None or frame.recording == recording
    ][:count]
    if len(selected) != count:
        raise ValueError(f"found {len(selected)} matched frames; requested {count}")
    return selected


def _remote_frame(image_path: str, camera: str) -> RemoteFrame:
    """Derive the matched LiDAR and depth paths from one image path."""
    path = Path(image_path)
    parts = list(path.parts)
    try:
        directory_index = parts.index(f"images_{camera}")
    except ValueError as error:
        raise ValueError(f"unexpected HELVIPAD image path: {image_path}") from error
    return RemoteFrame(
        image_path=image_path,
        lidar_path=_sibling_path(parts, directory_index, "LiDAR_pcd", ".pcd"),
        depth_path=_sibling_path(parts, directory_index, "depth_maps", ".png"),
        recording=path.parent.name,
        source_stem=path.stem,
    )


def _sibling_path(
    parts: list[str],
    directory_index: int,
    directory: str,
    suffix: str,
) -> str:
    """Rewrite one image path into a matching path in a sibling directory."""
    rewritten = list(parts)
    rewritten[directory_index] = directory
    return str(Path(*rewritten).with_suffix(suffix))


def _download_calibration(output: Path) -> Path:
    """Download and normalize the known malformed upstream JSON file."""
    calibration_text = _fetch_text(_raw_url("calibration.json"))
    normalized = normalize_helvipad_calibration(calibration_text)
    path = output / "calibration.json"
    path.write_text(normalized, encoding="utf-8")
    return path


def _download_frames(
    frames: list[RemoteFrame],
    output: Path,
) -> list[dict[str, str]]:
    """Download all selected frame pairs into stable local directories."""
    records = []
    for index, frame in enumerate(frames):
        frame_id = f"frame_{index:03d}"
        frame_directory = output / frame_id
        image_path = frame_directory / "image.png"
        lidar_path = frame_directory / "lidar.pcd"
        _download_image(frame.image_path, image_path)
        _download_file(frame.lidar_path, lidar_path)
        _download_file(frame.depth_path, frame_directory / "reference_depth.png")
        _validate_frame(image_path, lidar_path)
        records.append(_manifest_record(frame, frame_id))
    return records


def _download_image(remote_path: str, local_path: Path) -> None:
    """Download a JPEG image and store a validated PNG."""
    if local_path.exists() and _read_image(local_path) is not None:
        return
    temporary_path = local_path.with_suffix(".download.jpg")
    _download_file(remote_path, temporary_path)
    image = _read_image(temporary_path)
    if image is None:
        raise ValueError(f"downloaded image is invalid: {remote_path}")
    if not write_bgr_image(local_path, image):
        raise OSError(f"could not write image: {local_path}")
    temporary_path.unlink()


def _download_file(remote_path: str, local_path: Path) -> None:
    """Download one Hub file atomically, keeping valid existing files."""
    if local_path.exists() and local_path.stat().st_size > 0:
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = local_path.with_suffix(local_path.suffix + ".part")
    with urlopen(_resolve_url(remote_path), timeout=60) as response:
        with temporary_path.open("wb") as output_stream:
            shutil.copyfileobj(response, output_stream)
    temporary_path.replace(local_path)


def _fetch_text(url: str) -> str:
    """Fetch UTF-8 text from a public URL."""
    with urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def _read_image(path: Path):
    """Read a color image without changing its channel order."""
    return read_bgr_image(path)


def _validate_frame(image_path: Path, lidar_path: Path) -> None:
    """Validate that both local sensor files are readable and non-empty."""
    image = _read_image(image_path)
    if image is None or image.size == 0:
        raise ValueError(f"invalid image: {image_path}")
    points = load_xyz_pcd(lidar_path)
    if points.shape[0] == 0:
        raise ValueError(f"empty point cloud: {lidar_path}")


def _projection_metadata(
    records: list[dict[str, str]],
    output: Path,
) -> dict[str, int]:
    """Record HELVIPAD's crop within its full equirectangular panorama."""
    first_image = _read_image(output / records[0]["image"])
    if first_image is None:
        raise ValueError("could not inspect downloaded image dimensions")
    height, width = first_image.shape[:2]
    full_height = width // 2
    crop_top = full_height // 5
    if crop_top + height > full_height:
        raise ValueError("HELVIPAD image crop is inconsistent with its width")
    return {
        "width": width,
        "height": height,
        "full_height": full_height,
        "crop_top": crop_top,
    }


def _manifest_record(frame: RemoteFrame, frame_id: str) -> dict[str, str]:
    """Build one local/remote pairing record."""
    return {
        "id": frame_id,
        "image": f"{frame_id}/image.png",
        "lidar": f"{frame_id}/lidar.pcd",
        "reference_depth": f"{frame_id}/reference_depth.png",
        "recording": frame.recording,
        "source_frame": frame.source_stem,
        "source_image": frame.image_path,
        "source_lidar": frame.lidar_path,
        "source_depth": frame.depth_path,
    }


def _build_manifest(
    split: str,
    camera: str,
    calibration: str,
    frames: list[dict[str, str]],
    projection: dict[str, int],
) -> dict:
    """Build a versioned local subset manifest."""
    return {
        "schema_version": 1,
        "dataset": REPOSITORY,
        "revision": REVISION,
        "split": split,
        "camera": camera,
        "calibration": calibration,
        "projection": projection,
        "frames": frames,
    }


def _raw_url(remote_path: str) -> str:
    """Return a URL for a small Git-backed text file."""
    return f"{BASE_URL}/raw/{REVISION}/{quote(remote_path, safe='/')}"


def _resolve_url(remote_path: str) -> str:
    """Return a URL that resolves regular, LFS, or Xet dataset data."""
    return f"{BASE_URL}/resolve/{REVISION}/{quote(remote_path, safe='/')}"


def _validate_options(count: int, split: str, camera: str) -> None:
    """Validate user-selectable subset options."""
    if count <= 0:
        raise ValueError("count must be positive")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    if camera not in {"top", "bottom"}:
        raise ValueError("camera must be top or bottom")


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse bootstrap command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--camera", choices=("top", "bottom"), default="bottom")
    parser.add_argument("--recording")
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the command-line data bootstrapper."""
    options = _parse_args(arguments)
    manifest = bootstrap(
        output=options.output,
        count=options.count,
        split=options.split,
        camera=options.camera,
        recording=options.recording,
    )
    print(f"Downloaded {options.count} matched HELVIPAD frames")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
