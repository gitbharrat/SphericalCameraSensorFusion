"""Use cases that produce project artifacts from HELVIPAD frames."""

from dataclasses import replace
from pathlib import Path

from spherical_camera_sensor_fusion.datasets.helvipad import HelvipadDataset
from spherical_camera_sensor_fusion.fusion.projector import fuse_frame
from spherical_camera_sensor_fusion.geometry.transforms import perturb_transform
from spherical_camera_sensor_fusion.models import Calibration, Frame
from spherical_camera_sensor_fusion.visualization.overlay import (
    compose_comparison,
    draw_lidar_overlay,
    write_rgb_image,
)
from spherical_camera_sensor_fusion.visualization.pointcloud import (
    save_ply,
    save_point_cloud_preview,
    show_point_cloud,
)
from spherical_camera_sensor_fusion.validation.reference_depth import (
    DepthAgreement,
    compare_with_reference,
    load_reference_depth,
)
from spherical_camera_sensor_fusion.visualization.webviewer import save_web_viewer

REFERENCE_CAMERA = "bottom"


def create_frame_artifacts(
    dataset: HelvipadDataset,
    frame_index: int,
    artifacts_root: Path,
) -> Path:
    """Create the raw, projection, and colorized outputs for one frame."""
    frame = dataset[frame_index]
    result = fuse_frame(frame, dataset.camera())
    output = artifacts_root / frame.frame_id
    output.mkdir(parents=True, exist_ok=True)
    write_rgb_image(output / "image.png", frame.image)
    save_point_cloud_preview(frame.points_lidar, output / "raw_lidar.png")
    overlay = draw_lidar_overlay(frame.image, result.projection)
    write_rgb_image(output / "lidar_overlay.png", overlay)
    save_ply(result.cloud, output / "rgb_cloud.ply")
    save_point_cloud_preview(
        result.cloud.xyz,
        output / "rgb_cloud.png",
        result.cloud.rgb,
    )
    save_web_viewer(result.cloud, output / "viewer.html", frame.frame_id)
    return output


def create_projection_artifact(
    dataset: HelvipadDataset,
    frame_index: int,
    artifacts_root: Path,
) -> Path:
    """Create a depth-colored LiDAR overlay for one frame."""
    frame = dataset[frame_index]
    projection = fuse_frame(frame, dataset.camera()).projection
    output = artifacts_root / frame.frame_id / "lidar_overlay.png"
    write_rgb_image(output, draw_lidar_overlay(frame.image, projection))
    return output


def create_rgb_cloud_artifacts(
    dataset: HelvipadDataset,
    frame_index: int,
    artifacts_root: Path,
) -> Path:
    """Create PLY, static, and interactive RGB point-cloud outputs."""
    frame = dataset[frame_index]
    cloud = fuse_frame(frame, dataset.camera()).cloud
    output = artifacts_root / frame.frame_id
    save_ply(cloud, output / "rgb_cloud.ply")
    save_point_cloud_preview(cloud.xyz, output / "rgb_cloud.png", cloud.rgb)
    save_web_viewer(cloud, output / "viewer.html", frame.frame_id)
    return output


def create_web_viewer(
    dataset: HelvipadDataset,
    frame_index: int,
    artifacts_root: Path,
) -> Path:
    """Create the standalone interactive viewer for one frame."""
    frame = dataset[frame_index]
    cloud = fuse_frame(frame, dataset.camera()).cloud
    output = artifacts_root / frame.frame_id / "viewer.html"
    return save_web_viewer(cloud, output, frame.frame_id)


def open_native_viewer(dataset: HelvipadDataset, frame_index: int) -> None:
    """Show one colorized cloud in Open3D when that optional extra exists."""
    frame = dataset[frame_index]
    show_point_cloud(fuse_frame(frame, dataset.camera()).cloud)


def validate_projection(
    dataset: HelvipadDataset,
    frame_index: int,
) -> DepthAgreement:
    """Check one projection against HELVIPAD's own published depth map."""
    if dataset.camera_name != REFERENCE_CAMERA:
        raise ValueError(
            f"published depth maps describe the {REFERENCE_CAMERA} camera; "
            f"this subset was built from {dataset.camera_name}"
        )
    frame = dataset[frame_index]
    projection = fuse_frame(frame, dataset.camera()).projection
    reference = load_reference_depth(dataset.reference_depth_path(frame_index))
    return compare_with_reference(projection, reference)


def create_extrinsic_ablation(
    dataset: HelvipadDataset,
    frame_index: int,
    artifacts_root: Path,
) -> Path:
    """Compare correct calibration against yaw and translation errors."""
    frame = dataset[frame_index]
    camera = dataset.camera()
    correct = fuse_frame(frame, camera).projection
    wrong_frame = _perturbed_frame(frame)
    wrong = fuse_frame(wrong_frame, camera).projection
    correct_overlay = draw_lidar_overlay(frame.image, correct)
    wrong_overlay = draw_lidar_overlay(frame.image, wrong)
    comparison = compose_comparison(
        correct_overlay,
        wrong_overlay,
        "CORRECT EXTRINSIC",
        "WRONG: YAW +5 DEG, X +10 CM",
    )
    output = artifacts_root / "extrinsic_ablation.png"
    write_rgb_image(output, comparison)
    return output


def _perturbed_frame(frame: Frame) -> Frame:
    """Return a frame with intentionally incorrect calibration."""
    transform = perturb_transform(frame.calibration.camera_from_lidar)
    calibration = Calibration(camera_from_lidar=transform)
    return replace(frame, calibration=calibration)
