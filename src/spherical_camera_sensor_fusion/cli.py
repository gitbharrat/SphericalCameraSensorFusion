"""Command-line interface for SphericalCameraSensorFusion."""

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import Sequence

from spherical_camera_sensor_fusion.application import (
    create_extrinsic_ablation,
    create_frame_artifacts,
    create_projection_artifact,
    create_rgb_cloud_artifacts,
    create_web_viewer,
    open_native_viewer,
    validate_projection,
)
from spherical_camera_sensor_fusion.datasets.helvipad import HelvipadDataset
from spherical_camera_sensor_fusion.validation.reference_depth import DepthAgreement

DEFAULT_DATA_ROOT = Path("data/helvipad")
DEFAULT_ARTIFACTS_ROOT = Path("artifacts")
COMMANDS = ("run", "projection", "ablation", "rgb", "viewer", "validate")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run a selected experiment or the complete pipeline."""
    options = _parse_args(_arguments_with_default(arguments))
    dataset = HelvipadDataset(options.data_root, lens=options.lens)
    if options.command == "validate":
        agreement = validate_projection(dataset, options.frame)
        _print_agreement(agreement, options.frame)
        return 0 if agreement.passed else 1
    output = _execute(options, dataset)
    print(f"Created: {output}")
    return 0


def _print_agreement(agreement: DepthAgreement, frame_index: int) -> None:
    """Report how closely the projection reproduces the reference depth."""
    print(f"Projection vs HELVIPAD reference depth (frame {frame_index})")
    for label, value in _agreement_rows(agreement).items():
        print(f"  {label:<26}{value}")
    print("  PASS" if agreement.passed else "  FAIL")


def _agreement_rows(agreement: DepthAgreement) -> dict[str, str]:
    """Format one agreement report as ordered label/value rows."""
    bias = f"u {agreement.horizontal_bias_px:+.3f}  v {agreement.vertical_bias_px:+.3f}"
    return {
        "projected points": f"{agreement.point_count}",
        "reference depth pixels": f"{agreement.reference_count}",
        "matched within 1 px": f"{agreement.matched_fraction:.1%}",
        "landed on exact pixel": f"{agreement.exact_pixel_fraction:.1%}",
        "median depth error": f"{agreement.median_error_m:.4f} m",
        "pixel bias": bias,
    }


def _execute(options: argparse.Namespace, dataset: HelvipadDataset) -> Path:
    """Dispatch a parsed command to its application use case."""
    if options.command == "projection":
        return create_projection_artifact(
            dataset,
            options.frame,
            options.artifacts_root,
        )
    if options.command == "ablation":
        return create_extrinsic_ablation(
            dataset,
            options.frame,
            options.artifacts_root,
        )
    if options.command == "viewer":
        return _run_viewer(options, dataset)
    if options.command == "rgb":
        return create_rgb_cloud_artifacts(
            dataset,
            options.frame,
            options.artifacts_root,
        )
    return create_frame_artifacts(dataset, options.frame, options.artifacts_root)


def _run_viewer(options: argparse.Namespace, dataset: HelvipadDataset) -> Path:
    """Create the interactive viewer and show it unless asked not to."""
    if options.open3d:
        open_native_viewer(dataset, options.frame)
    page = create_web_viewer(dataset, options.frame, options.artifacts_root)
    if not options.no_open:
        webbrowser.open(page.resolve().as_uri())
    return page


def _parse_args(arguments: Sequence[str]) -> argparse.Namespace:
    """Parse application arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in _command_help().items():
        _add_common_arguments(subparsers.add_parser(command, help=help_text))
    viewer_parser = subparsers.choices["viewer"]
    viewer_parser.add_argument("--no-open", action="store_true")
    viewer_parser.add_argument("--open3d", action="store_true")
    return parser.parse_args(arguments)


def _command_help() -> dict[str, str]:
    """Describe every supported command."""
    return {
        "run": "create all frame outputs",
        "projection": "create the LiDAR overlay",
        "ablation": "compare correct and wrong extrinsics",
        "rgb": "create the RGB point cloud",
        "viewer": "open the interactive 3D point-cloud viewer",
        "validate": "check the projection against published depth maps",
    }


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add dataset and output options shared by every command."""
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=DEFAULT_ARTIFACTS_ROOT,
    )
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--lens",
        choices=("front_lens", "back_lens"),
        default="back_lens",
    )


def _arguments_with_default(arguments: Sequence[str] | None) -> list[str]:
    """Use the complete pipeline when no command is supplied."""
    supplied = list(sys.argv[1:] if arguments is None else arguments)
    if not supplied or supplied[0] not in COMMANDS:
        supplied.insert(0, "run")
    return supplied


if __name__ == "__main__":
    raise SystemExit(main())
