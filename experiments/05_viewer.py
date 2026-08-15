#!/usr/bin/env python3
"""Open the interactive 3D point-cloud viewer for one frame."""

import sys

from spherical_camera_sensor_fusion.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["viewer", *sys.argv[1:]]))
