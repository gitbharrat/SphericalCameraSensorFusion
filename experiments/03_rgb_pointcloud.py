#!/usr/bin/env python3
"""Generate a colorized XYZRGB point cloud."""

import sys

from spherical_camera_sensor_fusion.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["rgb", *sys.argv[1:]]))
