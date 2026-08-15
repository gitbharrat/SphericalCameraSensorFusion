#!/usr/bin/env python3
"""Check the projection against HELVIPAD's published depth maps."""

import sys

from spherical_camera_sensor_fusion.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["validate", *sys.argv[1:]]))
