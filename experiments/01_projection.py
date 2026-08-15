#!/usr/bin/env python3
"""Generate the LiDAR projection overlay experiment."""

import sys

from spherical_camera_sensor_fusion.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["projection", *sys.argv[1:]]))
