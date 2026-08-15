#!/usr/bin/env python3
"""Compare the supplied extrinsic with an intentionally wrong one."""

import sys

from spherical_camera_sensor_fusion.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["ablation", *sys.argv[1:]]))
